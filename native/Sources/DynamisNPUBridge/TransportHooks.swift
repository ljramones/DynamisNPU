// N2 transport hooks, compiled only into the test-hook library
// (-D DNPU_TEST_HOOKS). The production library compiles this file to nothing.
//
//   - TransportModel: a synthetic model built from a JSON spec. Each input has a
//     declared scalar type and shape (-1 = dynamic) and, optionally, the element
//     strides and interleave layout of the NDArray the bridge allocates for it.
//     Fresh input storage is filled with the canary byte 0xA5 before the bridge
//     writes, so padding the bridge must not touch is observable. Each output is
//     either copied from a named input into an NDArray with chosen strides, or
//     taken from an injection. The copy is an independent coordinate walk over
//     both arrays' own strides; it shares no code with Layout.swift.
//   - Observation: the raw bytes, strides and storage size of a session's
//     current input NDArray, and the same input read element by element through
//     Core AI's own addressing (NDArray.View subscript(scalarAt:)), with no
//     DynamisNPU layout code involved.
//   - Injection: the next run of a transport model returns, for one output, an
//     NDArray of any supported scalar type, shape, element strides and
//     interleave layout whose storage holds caller-chosen raw bytes.
//   - Planted faults: one-shot corruptions of the transfer path (axis, binding,
//     stride unit, byte order, offset, truncation) applied by the bridge's
//     TestHook call sites, so the byte detectors can be shown to detect.

#if DNPU_TEST_HOOKS

import CoreAI
import Foundation

let canaryByte: UInt8 = 0xA5

func coreAIType(_ code: Int32) throws -> NDArray.ScalarType {
    switch code {
    case 1: .float32
    case 2: .float16
    case 3: .bfloat16
    case 4: .int32
    case 5: .int64
    case 6: .int16
    case 7: .int8
    case 8: .uint8
    case 9: .uint16
    case 10: .uint32
    case 11: .bool
    case -1: .float64   // a type ABI 2 cannot transfer (scalar code 0)
    default: throw BridgeError(Status.invalidArgument, "test scalar code \(code)")
    }
}

func coreAITypeSize(_ code: Int32) -> Int { code == -1 ? 8 : (elementSize(code) ?? 0) }

/// Allocates an NDArray with optional element strides and interleave layout.
func allocateArray(shape: [Int], code: Int32, strides: [Int]?, interleave: (Int, Int)?) throws -> NDArray {
    let type = try coreAIType(code)
    if let interleave {
        let st = strides ?? NDArray(shape: shape, scalarType: type).strides
        return NDArray(shape: shape, scalarType: type, strides: st,
                       interleaveLayout: NDArray.InterleaveLayout(dimension: interleave.0, factor: interleave.1))
    }
    if let strides { return NDArray(shape: shape, scalarType: type, strides: strides) }
    return NDArray(shape: shape, scalarType: type)
}

func fill(_ array: inout NDArray, with byte: UInt8) throws {
    try writeStorage(of: &array) { storage in
        if let base = storage.baseAddress { memset(base, Int32(byte), storage.count) }
    }
}

/// Independent reference: byte offset of each logical element (row-major order) from coordinates and
/// element strides. Unit dimensions contribute nothing. No code shared with Layout.swift.
func referenceByteOffsets(shape: [Int], elementStrides: [Int], elementSize: Int) -> [Int] {
    let count = shape.reduce(1, *)
    var out: [Int] = []
    out.reserveCapacity(count)
    for linear in 0..<count {
        var rest = linear
        var offset = 0
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            let i = rest % shape[d]
            rest /= shape[d]
            if shape[d] > 1 { offset += i * elementStrides[d] * elementSize }
        }
        out.append(offset)
    }
    return out
}

// MARK: - Transport model

struct BindingSpec: Sendable {
    let name: String
    let code: Int32
    let shape: [Int]
    let strides: [Int]?
    let interleave: (Int, Int)?
    let from: String?
}

final class TransportModel: ModelBackend, @unchecked Sendable {
    let inputs: [BindingSpec]
    let outputs: [BindingSpec]
    let functionNames = ["main"]
    private let lock = NSLock()
    private var injected: [String: NDArray] = [:]
    private var writes = 0
    private var runs = 0
    private var outputSwap: (String, String)?

    init(json: String) throws {
        guard let data = json.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw BridgeError(Status.invalidArgument, "transport model spec is not a JSON object")
        }
        func bindings(_ key: String) throws -> [BindingSpec] {
            guard let list = root[key] as? [[String: Any]] else { return [] }
            return try list.map { b in
                guard let name = b["name"] as? String, let code = (b["type"] as? NSNumber)?.int32Value,
                      let shape = (b["shape"] as? [NSNumber])?.map(\.intValue) else {
                    throw BridgeError(Status.invalidArgument, "binding needs name, type and shape: \(b)")
                }
                let strides = (b["strides"] as? [NSNumber])?.map(\.intValue)
                let il = (b["interleave"] as? [NSNumber])?.map(\.intValue)
                return BindingSpec(name: name, code: code, shape: shape, strides: strides,
                                   interleave: il.flatMap { $0.count == 2 ? ($0[0], $0[1]) : nil },
                                   from: b["from"] as? String)
            }
        }
        inputs = try bindings("inputs")
        outputs = try bindings("outputs")
        guard !outputs.isEmpty else { throw BridgeError(Status.invalidArgument, "transport model has no outputs") }
    }

    func binding(_ kind: Int32, _ name: String) throws -> BindingSpec {
        let list = kind == ValueKind.input ? inputs : outputs
        guard let b = list.first(where: { $0.name == name }) else {
            throw BridgeError(Status.notFound, "main has no value '\(name)' of kind \(kind)")
        }
        return b
    }

    func valueNames(_ function: String, _ kind: Int32) throws -> [String] {
        guard function == "main" else { throw BridgeError(Status.notFound, "function '\(function)' not found; have [\"main\"]") }
        switch kind {
        case ValueKind.input: return inputs.map(\.name)
        case ValueKind.output: return outputs.map(\.name)
        case ValueKind.state: return []
        default: throw BridgeError(Status.invalidArgument, "value kind \(kind) is not input (0), output (1) or state (2)")
        }
    }

    func spec(_ b: BindingSpec, countWrites: Bool) -> ValueSpec {
        // Scalar code 0 for a type ABI 2 cannot transfer, as valueSpec reports for Core AI.
        let code = b.code == -1 ? Int32(0) : b.code
        return ValueSpec(scalarCode: code, shape: b.shape, interleaved: b.interleave != nil, allocate: { [self] given in
            if countWrites { self.lock.withLock { self.writes += 1 } }
            let staticShape = given == b.shape
            var array = (try? allocateArray(shape: given, code: b.code, strides: staticShape ? b.strides : nil,
                                            interleave: b.interleave))
                ?? NDArray(shape: given, scalarType: .float32)
            try? fill(&array, with: canaryByte)
            return array
        })
    }

    func valueSpec(_ function: String, _ kind: Int32, _ name: String) throws -> ValueSpec {
        _ = try valueNames(function, kind)
        return spec(try binding(kind, name), countWrites: false)
    }

    func reportFields() -> [String: Any] {
        ["backend": "synthetic-transport-test", "permitted_kinds": ["cpu"], "preferred_kind": NSNull(),
         "specialization_source": "synthetic"]
    }

    func openFunction(_ name: String) throws -> any FunctionBackend {
        guard name == "main" else { throw BridgeError(Status.notFound, "function '\(name)' not found; have [\"main\"]") }
        return TransportFunction(model: self)
    }

    func inject(_ name: String, _ array: NDArray) { lock.withLock { injected[name] = array } }
    func takeInjection(_ name: String) -> NDArray? { lock.withLock { injected.removeValue(forKey: name) } }
    func countRun() { lock.withLock { runs += 1 } }
    func counters() -> (writes: Int, runs: Int) { lock.withLock { (writes, runs) } }
    func plantOutputSwap(_ a: String, _ b: String) { lock.withLock { outputSwap = (a, b) } }
    func takeOutputSwap() -> (String, String)? { lock.withLock { defer { outputSwap = nil }; return outputSwap } }
}

final class TransportFunction: FunctionBackend, @unchecked Sendable {
    let model: TransportModel
    let inputNames: [String]
    let outputNames: [String]

    init(model: TransportModel) {
        self.model = model
        self.inputNames = model.inputs.map(\.name)
        self.outputNames = model.outputs.map(\.name)
    }

    func inputSpec(_ name: String) throws -> ValueSpec {
        model.spec(try model.binding(ValueKind.input, name), countWrites: true)
    }

    func run(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        TestHook.reach(.runBegin)
        model.countRun()
        var produced: [String: NDArray] = [:]
        for out in model.outputs {
            if let injected = model.takeInjection(out.name) {
                produced[out.name] = injected
                continue
            }
            guard let from = out.from, let source = inputs[from] else {
                throw BridgeError(Status.executionFailed, "transport output '\(out.name)' has no injection and no source")
            }
            var array = try allocateArray(shape: source.shape, code: out.code, strides: out.strides, interleave: nil)
            try fill(&array, with: canaryByte)
            let size = coreAITypeSize(out.code)
            let src = referenceByteOffsets(shape: source.shape, elementStrides: source.strides, elementSize: size)
            let dst = referenceByteOffsets(shape: array.shape, elementStrides: array.strides, elementSize: size)
            try readStorage(of: source) { s in
                try writeStorage(of: &array) { d in
                    for (a, b) in zip(src, dst) where a + size <= s.count && b + size <= d.count {
                        (d.baseAddress! + b).copyMemory(from: s.baseAddress! + a, byteCount: size)
                    }
                }
            }
            produced[out.name] = array
        }
        if let swap = model.takeOutputSwap(), let x = produced[swap.0], let y = produced[swap.1] {
            produced[swap.0] = y
            produced[swap.1] = x
        }
        return produced
    }
}

func transportModel(_ handle: UnsafeMutableRawPointer?) throws -> TransportModel {
    try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
        guard let model = box.backend as? TransportModel else {
            throw BridgeError(Status.invalidArgument, "not a transport model")
        }
        return model
    }
}

/// Opens a transport model from a JSON spec (see TransportModel).
@_cdecl("dnpu_test_transport_model_open")
public func dnpu_test_transport_model_open(_ spec: UnsafePointer<CChar>?,
                                           _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> Int32 {
    guarded {
        let out = try aligned(out, "model out-pointer")
        out.pointee = nil
        let model = try TransportModel(json: try string(spec, "spec"))
        let decision = try PolicyTable.decide(1)
        let raw = try registry.register(.model, ModelBox(backend: model, policy: decision))
        out.pointee = .handle(raw)
        return Status.ok
    }
}

/// The transport model's input writes (allocations by dnpu_session_set_input) and backend runs.
@_cdecl("dnpu_test_transport_counters")
public func dnpu_test_transport_counters(_ model: UnsafeMutableRawPointer?, _ writes: UnsafeMutablePointer<Int64>?,
                                         _ runs: UnsafeMutablePointer<Int64>?) -> Int32 {
    guarded {
        let writes = try aligned(writes, "writes pointer")
        let runs = try aligned(runs, "runs pointer")
        let counters = try transportModel(model).counters()
        writes.pointee = Int64(counters.writes)
        runs.pointee = Int64(counters.runs)
        return Status.ok
    }
}

/// The next run of this transport model returns, for output `name`, an NDArray of scalar code `type`
/// (-1: float64, which ABI 2 cannot transfer), `shape` and element `strides` (null: Core AI's default),
/// optionally interleaved (factor > 0), whose storage starts with `byteCount` bytes from `bytes`; the
/// rest of the storage holds the canary byte.
@_cdecl("dnpu_test_inject_output")
public func dnpu_test_inject_output(_ model: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?, _ type: Int32,
                                    _ rank: Int32, _ shape: UnsafePointer<Int64>?, _ strides: UnsafePointer<Int64>?,
                                    _ interleaveDimension: Int32, _ interleaveFactor: Int32,
                                    _ bytes: UnsafeRawPointer?, _ byteCount: UInt64) -> Int32 {
    guarded {
        let name = try string(name, "output name")
        let transport = try transportModel(model)
        guard transport.outputs.contains(where: { $0.name == name }) else {
            throw BridgeError(Status.notFound, "transport model has no output '\(name)'")
        }
        guard (0...8).contains(rank) else { throw BridgeError(Status.invalidArgument, "rank \(rank)") }
        var dims: [Int] = []
        var st: [Int]?
        if rank > 0 {
            let s = try aligned(shape, "shape")
            dims = (0..<Int(rank)).map { Int(s[$0]) }
            if let strides { st = (0..<Int(rank)).map { Int(strides[$0]) } }
        }
        var array = try allocateArray(shape: dims, code: type, strides: st,
                                      interleave: interleaveFactor > 0 ? (Int(interleaveDimension), Int(interleaveFactor)) : nil)
        try fill(&array, with: canaryByte)
        if byteCount > 0 {
            guard let bytes else { throw BridgeError(Status.invalidArgument, "null bytes") }
            try writeStorage(of: &array) { storage in
                guard Int(byteCount) <= storage.count else {
                    throw BridgeError(Status.invalidArgument, "\(byteCount) bytes for storage of \(storage.count)")
                }
                storage.baseAddress!.copyMemory(from: bytes, byteCount: Int(byteCount))
            }
        }
        transport.inject(name, array)
        return Status.ok
    }
}

/// Element strides and storage size of an NDArray the given arguments would allocate, so a test can
/// lay out injected bytes without guessing Core AI's default strides.
@_cdecl("dnpu_test_array_layout")
public func dnpu_test_array_layout(_ type: Int32, _ rank: Int32, _ shape: UnsafePointer<Int64>?,
                                   _ strides: UnsafePointer<Int64>?, _ outStrides: UnsafeMutablePointer<Int64>?,
                                   _ storageBytes: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let storageBytes = try aligned(storageBytes, "storage bytes pointer")
        guard (0...8).contains(rank) else { throw BridgeError(Status.invalidArgument, "rank \(rank)") }
        var dims: [Int] = []
        var st: [Int]?
        if rank > 0 {
            let s = try aligned(shape, "shape")
            dims = (0..<Int(rank)).map { Int(s[$0]) }
            if let strides { st = (0..<Int(rank)).map { Int(strides[$0]) } }
        }
        let array = try allocateArray(shape: dims, code: type, strides: st, interleave: nil)
        if rank > 0 {
            let out = try aligned(outStrides, "strides out-pointer")
            for (d, v) in array.strides.enumerated() { out[d] = Int64(v) }
        }
        storageBytes.pointee = UInt64(try readStorage(of: array) { $0.count })
        return Status.ok
    }
}

/// Swaps outputs `a` and `b` in the next run of this transport model (a planted binding fault on the
/// output path, as if the backend's results were matched to the wrong names).
@_cdecl("dnpu_test_swap_next_outputs")
public func dnpu_test_swap_next_outputs(_ model: UnsafeMutableRawPointer?, _ a: UnsafePointer<CChar>?,
                                        _ b: UnsafePointer<CChar>?) -> Int32 {
    guarded {
        try transportModel(model).plantOutputSwap(try string(a, "output a"), try string(b, "output b"))
        return Status.ok
    }
}

// MARK: - Observation of a session's input storage

func currentInput(_ handle: UnsafeMutableRawPointer?, _ name: String) throws -> NDArray {
    try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
        try session.lock.withLock {
            guard let array = session.inputs[name] else { throw BridgeError(Status.notFound, "input '\(name)' is not set") }
            return array
        }
    }
}

/// Copies the raw storage of the session's current input NDArray `name` (no layout interpretation) into
/// `buffer`, and reports its element strides, storage size, rank and whether it is interleaved.
@_cdecl("dnpu_test_input_storage")
public func dnpu_test_input_storage(_ session: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                    _ buffer: UnsafeMutableRawPointer?, _ capacity: UInt64,
                                    _ storageBytes: UnsafeMutablePointer<UInt64>?, _ strides: UnsafeMutablePointer<Int64>?,
                                    _ maxRank: Int32, _ rank: UnsafeMutablePointer<Int32>?,
                                    _ interleaved: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let name = try string(name, "input name")
        let storageBytes = try aligned(storageBytes, "storage bytes pointer")
        let rank = try aligned(rank, "rank pointer")
        let interleaved = try aligned(interleaved, "interleaved pointer")
        let array = try currentInput(session, name)
        rank.pointee = Int32(array.strides.count)
        interleaved.pointee = array.interleaveLayout == nil ? 0 : 1
        if let strides {
            for (d, v) in array.strides.prefix(Int(max(0, maxRank))).enumerated() { strides[d] = Int64(v) }
        }
        return try readStorage(of: array) { storage in
            storageBytes.pointee = UInt64(storage.count)
            guard capacity >= UInt64(storage.count) else {
                throw BridgeError(Status.bufferTooSmall, "storage has \(storage.count) bytes, capacity is \(capacity)")
            }
            if storage.count > 0 {
                guard let buffer else { throw BridgeError(Status.invalidArgument, "null buffer") }
                buffer.copyMemory(from: storage.baseAddress!, byteCount: storage.count)
            }
            return Status.ok
        }
    }
}

func readElements<T: BitwiseCopyable>(_ array: NDArray, _ type: T.Type, into out: UnsafeMutableRawPointer) throws {
    let shape = array.shape
    let size = MemoryLayout<T>.size
    let count = shape.reduce(1, *)
    let view = array.view(as: T.self)
    var index = [Int](repeating: 0, count: shape.count)
    for linear in 0..<count {
        var rest = linear
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            index[d] = rest % shape[d]
            rest /= shape[d]
        }
        let value: T
        switch shape.count {
        case 1:
            let i: InlineArray<1, Int> = [index[0]]
            value = view[scalarAt: i]
        case 2:
            let i: InlineArray<2, Int> = [index[0], index[1]]
            value = view[scalarAt: i]
        case 3:
            let i: InlineArray<3, Int> = [index[0], index[1], index[2]]
            value = view[scalarAt: i]
        case 4:
            let i: InlineArray<4, Int> = [index[0], index[1], index[2], index[3]]
            value = view[scalarAt: i]
        default:
            throw BridgeError(Status.unsupported, "Core AI element observation supports rank 1 to 4, not \(shape.count)")
        }
        withUnsafeBytes(of: value) { (out + linear * size).copyMemory(from: $0.baseAddress!, byteCount: size) }
    }
}

/// Reads the session's current input `name` element by element through Core AI's own addressing
/// (NDArray.View subscript(scalarAt:)) into dense row-major bytes. Independent of Layout.swift.
@_cdecl("dnpu_test_input_logical")
public func dnpu_test_input_logical(_ session: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                    _ buffer: UnsafeMutableRawPointer?, _ capacity: UInt64,
                                    _ written: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let name = try string(name, "input name")
        let written = try aligned(written, "written pointer")
        let array = try currentInput(session, name)
        let code = scalarCode(array.scalarType)
        guard let size = elementSize(code) else { throw BridgeError(Status.unsupported, "scalar type \(array.scalarType)") }
        let count = array.shape.reduce(1, *)
        let bytes = count * size
        guard capacity >= UInt64(bytes) else {
            throw BridgeError(Status.bufferTooSmall, "logical form has \(bytes) bytes, capacity is \(capacity)")
        }
        guard let buffer else { throw BridgeError(Status.invalidArgument, "null buffer") }
        switch array.scalarType {
        case .float32: try readElements(array, Float.self, into: buffer)
        case .float16: try readElements(array, Float16.self, into: buffer)
        case .int32: try readElements(array, Int32.self, into: buffer)
        case .uint32: try readElements(array, UInt32.self, into: buffer)
        case .int64: try readElements(array, Int64.self, into: buffer)
        case .int16: try readElements(array, Int16.self, into: buffer)
        case .uint16: try readElements(array, UInt16.self, into: buffer)
        case .int8: try readElements(array, Int8.self, into: buffer)
        case .uint8: try readElements(array, UInt8.self, into: buffer)
        default: throw BridgeError(Status.unsupported, "no element observer for \(array.scalarType)")
        }
        written.pointee = UInt64(bytes)
        return Status.ok
    }
}

// MARK: - Planted faults

enum FaultKind: Int32, Sendable {
    /// The last two axes are exchanged: element (..., i, j) receives the value of (..., j, i) of the transposed shape.
    case axis = 1
    /// Two equal-shaped bindings exchange their data (input: at submission; output: in the backend's results).
    case binding = 2
    /// Element strides are used as byte strides.
    case strideUnit = 3
    /// Every element's bytes are reversed.
    case byteOrder = 4
    /// Every element lands one element later along the row-major walk; the first position keeps the
    /// canary and the last element is lost.
    case offset = 5
    /// The copy stops one element short: the last element keeps the canary.
    case truncation = 6
    /// Input only: the next set_input of the binding obtains its storage and is then refused, so the
    /// bridge discards that storage (N2.4 partial-failure accounting). Applies to any model.
    case refuseAfterAllocation = 7
}

enum FaultDirection: Int32, Sendable { case input = 0, output = 1 }

struct PlantedFault: Sendable {
    let kind: FaultKind
    let direction: FaultDirection
    let name: String
    let other: String
}

final class FaultState: @unchecked Sendable {
    let lock = NSLock()
    var planted: [PlantedFault] = []
}

enum PlantedFaults {
    static let state = FaultState()

    static func plant(_ fault: PlantedFault) { state.lock.withLock { state.planted.append(fault) } }
    static func clear() { state.lock.withLock { state.planted.removeAll() } }

    /// Takes the first planted non-binding fault for this direction and binding.
    static func take(_ direction: FaultDirection, _ name: String) -> PlantedFault? {
        state.lock.withLock {
            guard let i = state.planted.firstIndex(where: {
                $0.direction == direction && $0.name == name && $0.kind != .binding && $0.kind != .refuseAfterAllocation
            }) else { return nil }
            return state.planted.remove(at: i)
        }
    }

    /// Takes a planted refusal after allocation for this input.
    static func takeRefusal(_ name: String) -> PlantedFault? {
        state.lock.withLock {
            guard let i = state.planted.firstIndex(where: { $0.kind == .refuseAfterAllocation && $0.name == name }) else {
                return nil
            }
            return state.planted.remove(at: i)
        }
    }

    static func takeBinding(_ direction: FaultDirection) -> PlantedFault? {
        state.lock.withLock {
            guard let i = state.planted.firstIndex(where: { $0.direction == direction && $0.kind == .binding }) else {
                return nil
            }
            return state.planted.remove(at: i)
        }
    }
}

enum FaultPlant {
    /// Dense bytes with the last two axes exchanged (the source read as if its last two dimensions were swapped).
    static func transposeLastTwo(_ dense: [UInt8], shape: [Int], size: Int) -> [UInt8] {
        guard shape.count >= 2 else { return dense }
        let m = shape[shape.count - 2], n = shape[shape.count - 1]
        let block = m * n
        var out = dense
        for base in stride(from: 0, to: dense.count / size, by: block) {
            for i in 0..<m {
                for j in 0..<n {
                    // Target (i, j) takes element (j, i) of the [n, m] reading, at linear j * m + i.
                    let from = (base + j * m + i) * size
                    let to = (base + i * n + j) * size
                    for k in 0..<size { out[to + k] = dense[from + k] }
                }
            }
        }
        return out
    }

    static func dense(from storage: UnsafeRawBufferPointer, _ plan: LayoutPlan) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: plan.denseBytes)
        out.withUnsafeMutableBytes { d in
            try? Layout.copyOut(from: storage, to: d.baseAddress!, capacity: plan.denseBytes, plan)
        }
        return out
    }

    static func unitMistakePlan(_ plan: LayoutPlan) -> LayoutPlan {
        // Element strides taken as bytes: the walk moves elementSize times too little.
        let byteStrides = zip(plan.shape, plan.elementStrides).map { $0 > 1 ? $1 : 0 }
        var extent = plan.byteOffset + plan.elementSize
        for (e, s) in zip(plan.shape, byteStrides) where e > 1 { extent += (e - 1) * s }
        return LayoutPlan(shape: plan.shape, elementStrides: plan.elementStrides, byteStrides: byteStrides,
                          byteOffset: plan.byteOffset, elementSize: plan.elementSize, elementCount: plan.elementCount,
                          denseBytes: plan.denseBytes, extentBytes: extent, rowMajor: false)
    }

    static func applyToInput(_ fault: PlantedFault, _ storage: UnsafeMutableRawBufferPointer, _ plan: LayoutPlan) {
        guard let base = storage.baseAddress, plan.elementCount > 0 else { return }
        let size = plan.elementSize
        let correct = dense(from: UnsafeRawBufferPointer(storage), plan)
        var faulty = correct
        var walkPlan = plan
        switch fault.kind {
        case .axis:
            faulty = transposeLastTwo(correct, shape: plan.shape, size: size)
        case .strideUnit:
            walkPlan = unitMistakePlan(plan)
        case .byteOrder:
            for e in 0..<plan.elementCount { faulty[e * size..<(e + 1) * size].reverse() }
        case .offset:
            faulty = [UInt8](repeating: canaryByte, count: size) + correct.dropLast(size)
        case .truncation:
            break
        case .binding, .refuseAfterAllocation:
            return
        }
        // Restore the storage to the canary, then write the faulty form.
        memset(base, Int32(canaryByte), storage.count)
        faulty.withUnsafeBytes { src in
            try? Layout.copyIn(from: src.baseAddress!, sourceBytes: plan.denseBytes, to: storage, walkPlan)
        }
        if fault.kind == .truncation {
            var last = 0
            Layout.forEachByteOffset(plan) { _, offset in last = offset }
            memset(base + last, Int32(canaryByte), size)
        }
    }

    static func applyToOutput(_ fault: PlantedFault, _ storage: UnsafeRawBufferPointer,
                              _ destination: UnsafeMutableRawPointer, _ plan: LayoutPlan) {
        guard plan.elementCount > 0 else { return }
        let size = plan.elementSize
        let correct = [UInt8](UnsafeRawBufferPointer(start: destination, count: plan.denseBytes))
        var faulty = correct
        switch fault.kind {
        case .axis:
            faulty = transposeLastTwo(correct, shape: plan.shape, size: size)
        case .strideUnit:
            let wrong = unitMistakePlan(plan)
            faulty.withUnsafeMutableBytes { d in
                try? Layout.copyOut(from: storage, to: d.baseAddress!, capacity: plan.denseBytes, wrong)
            }
        case .byteOrder:
            for e in 0..<plan.elementCount { faulty[e * size..<(e + 1) * size].reverse() }
        case .offset:
            faulty = [UInt8](repeating: canaryByte, count: size) + correct.dropLast(size)
        case .truncation:
            for k in (plan.denseBytes - size)..<plan.denseBytes { faulty[k] = canaryByte }
        case .binding, .refuseAfterAllocation:
            return
        }
        faulty.withUnsafeBytes { destination.copyMemory(from: $0.baseAddress!, byteCount: plan.denseBytes) }
    }
}

/// Plants a one-shot fault. direction 0: the next dnpu_session_set_input of `name` (binding: the next
/// submission exchanges inputs `name` and `other`); direction 1: the next dnpu_session_read_output of
/// `name` (binding: use dnpu_test_swap_next_outputs).
@_cdecl("dnpu_test_plant_fault")
public func dnpu_test_plant_fault(_ kind: Int32, _ direction: Int32, _ name: UnsafePointer<CChar>?,
                                  _ other: UnsafePointer<CChar>?) -> Int32 {
    guarded {
        guard let kind = FaultKind(rawValue: kind) else { throw BridgeError(Status.invalidArgument, "fault kind \(kind)") }
        guard let direction = FaultDirection(rawValue: direction) else {
            throw BridgeError(Status.invalidArgument, "fault direction \(direction)")
        }
        let name = try string(name, "binding name")
        let other = other == nil ? "" : try string(other, "other binding name")
        if kind == .binding && (direction != .input || other.isEmpty) {
            throw BridgeError(Status.invalidArgument, "an input binding fault needs the other input's name")
        }
        if kind == .refuseAfterAllocation && direction != .input {
            throw BridgeError(Status.invalidArgument, "a refusal after allocation applies to inputs only")
        }
        PlantedFaults.plant(PlantedFault(kind: kind, direction: direction, name: name, other: other))
        return Status.ok
    }
}

/// Removes every planted fault and reports how many were never applied.
@_cdecl("dnpu_test_clear_faults")
public func dnpu_test_clear_faults(_ remaining: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let remaining = try aligned(remaining, "remaining pointer")
        remaining.pointee = PlantedFaults.state.lock.withLock { Int32(PlantedFaults.state.planted.count) }
        PlantedFaults.clear()
        return Status.ok
    }
}

#endif
