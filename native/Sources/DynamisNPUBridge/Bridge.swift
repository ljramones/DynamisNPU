// DynamisNPU bridge: implements native/include/dynamis_npu.h (ABI 1) over Apple Core AI.
//
// Every exported function clears the calling thread's error, validates its
// handles against the live registry, and converts thrown BridgeErrors into
// status codes. Nothing here traps on caller input.

import CoreAI
import Foundation

// MARK: - Constants (mirror dynamis_npu.h)

let abiVersion: UInt32 = 1

enum Status {
    static let ok: Int32 = 0
    static let invalidArgument: Int32 = 1
    static let notFound: Int32 = 2
    static let unsupported: Int32 = 3
    static let typeMismatch: Int32 = 4
    static let shapeMismatch: Int32 = 5
    static let bufferTooSmall: Int32 = 6
    static let busy: Int32 = 7
    static let state: Int32 = 8
    static let loadFailed: Int32 = 9
    static let executionFailed: Int32 = 10
    static let unavailable: Int32 = 11
}

enum ValueKind {
    static let input: Int32 = 0
    static let output: Int32 = 1
    static let state: Int32 = 2
}

struct BridgeError: Error {
    let code: Int32
    let message: String
    init(_ code: Int32, _ message: String) {
        self.code = code
        self.message = message
    }
}

// MARK: - Thread-local error

private let errorKey: pthread_key_t = {
    var key = pthread_key_t()
    pthread_key_create(&key) { free($0) }
    return key
}()

nonisolated(unsafe) private let emptyCString: UnsafePointer<CChar> = UnsafePointer(strdup("")!)

private func setError(_ message: String?) {
    if let old = pthread_getspecific(errorKey) {
        free(old)
    }
    pthread_setspecific(errorKey, message.flatMap { strdup($0) })
}

@_cdecl("dnpu_error")
public func dnpu_error() -> UnsafePointer<CChar> {
    guard let current = pthread_getspecific(errorKey) else { return emptyCString }
    return UnsafePointer(current.assumingMemoryBound(to: CChar.self))
}

@_cdecl("dnpu_abi")
public func dnpu_abi() -> UInt32 { abiVersion }

private func guarded(_ body: () throws -> Int32) -> Int32 {
    setError(nil)
    do {
        return try body()
    } catch let error as BridgeError {
        setError(error.message)
        return error.code
    } catch {
        setError(String(describing: error))
        return Status.executionFailed
    }
}

private func guardedHandle(_ body: () throws -> UnsafeMutableRawPointer) -> UnsafeMutableRawPointer? {
    setError(nil)
    do {
        return try body()
    } catch let error as BridgeError {
        setError(error.message)
        return nil
    } catch {
        setError(String(describing: error))
        return nil
    }
}

private func guardedString(_ body: () throws -> UnsafePointer<CChar>) -> UnsafePointer<CChar>? {
    setError(nil)
    do {
        return try body()
    } catch let error as BridgeError {
        setError(error.message)
        return nil
    } catch {
        setError(String(describing: error))
        return nil
    }
}

// MARK: - Handle registry

final class Registry: @unchecked Sendable {
    static let shared = Registry()
    private let lock = NSLock()
    private var live: Set<UnsafeMutableRawPointer> = []

    func register(_ object: AnyObject) -> UnsafeMutableRawPointer {
        let handle = Unmanaged.passRetained(object).toOpaque()
        lock.withLock { _ = live.insert(handle) }
        return handle
    }

    func resolve<T: AnyObject>(_ handle: UnsafeMutableRawPointer?, as type: T.Type) throws -> T {
        guard let handle else { throw BridgeError(Status.invalidArgument, "null \(T.self) handle") }
        return try lock.withLock {
            guard live.contains(handle) else {
                throw BridgeError(Status.state, "unknown or released \(T.self) handle")
            }
            let object = Unmanaged<AnyObject>.fromOpaque(handle).takeUnretainedValue()
            guard let typed = object as? T else {
                throw BridgeError(Status.invalidArgument, "handle is a \(Swift.type(of: object)), not a \(T.self)")
            }
            return typed
        }
    }

    func unregister(_ handle: UnsafeMutableRawPointer) {
        let removed = lock.withLock { live.remove(handle) != nil }
        if removed {
            Unmanaged<AnyObject>.fromOpaque(handle).release()
        }
    }
}

// MARK: - Helpers

final class ResultBox<T>: @unchecked Sendable {
    var value: Result<T, any Error>?
}

/// Run async Core AI work to completion on the calling (non-Swift-concurrency) thread.
func blocking<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let box = ResultBox<T>()
    let done = DispatchSemaphore(value: 0)
    Task.detached {
        do {
            box.value = .success(try await body())
        } catch {
            box.value = .failure(error)
        }
        done.signal()
    }
    done.wait()
    guard let value = box.value else { throw BridgeError(Status.executionFailed, "async work produced no result") }
    return try value.get()
}

func string(_ pointer: UnsafePointer<CChar>?, _ what: String) throws -> String {
    guard let pointer else { throw BridgeError(Status.invalidArgument, "null \(what)") }
    return String(cString: pointer)
}

func kindName(_ kind: ComputeUnitKind) -> String {
    switch kind {
    case .cpu: "cpu"
    case .gpu: "gpu"
    case .neuralEngine: "neuralEngine"
    @unknown default: "unknown"
    }
}

func scalarCode(_ type: NDArray.ScalarType) -> Int32 {
    switch type {
    case .float32: 1
    case .float16: 2
    case .bfloat16: 3
    case .int32: 4
    case .int64: 5
    case .int16: 6
    case .int8: 7
    case .uint8: 8
    case .uint16: 9
    case .uint32: 10
    case .bool: 11
    default: 0
    }
}

func scalarName(_ code: Int32) -> String {
    ["other", "float32", "float16", "bfloat16", "int32", "int64", "int16", "int8", "uint8", "uint16", "uint32", "bool"]
        .indices.contains(Int(code))
        ? ["other", "float32", "float16", "bfloat16", "int32", "int64", "int16", "int8", "uint8", "uint16", "uint32", "bool"][Int(code)]
        : "code \(code)"
}

func elementSize(_ code: Int32) -> Int? {
    switch code {
    case 1, 4, 10: 4
    case 2, 3, 6, 9: 2
    case 7, 8, 11: 1
    case 5: 8
    default: nil
    }
}

func writeJSON(_ object: Any, _ buffer: UnsafeMutablePointer<CChar>?, _ capacity: UInt64,
               _ length: UnsafeMutablePointer<UInt64>?) throws -> Int32 {
    guard let length else { throw BridgeError(Status.invalidArgument, "null length pointer") }
    let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    length.pointee = UInt64(data.count)
    guard capacity >= UInt64(data.count) else {
        throw BridgeError(Status.bufferTooSmall, "report needs \(data.count) bytes, capacity is \(capacity)")
    }
    guard let buffer else { throw BridgeError(Status.invalidArgument, "null buffer") }
    data.withUnsafeBytes { raw in
        if let base = raw.baseAddress {
            UnsafeMutableRawPointer(buffer).copyMemory(from: base, byteCount: data.count)
        }
    }
    return Status.ok
}

/// Iterate a row-major index space, passing the linear index and the strided element offset.
func forEachOffset(shape: [Int], strides: [Int], _ body: (Int, Int) -> Void) {
    let count = shape.reduce(1, *)
    guard count > 0 else { return }
    var index = [Int](repeating: 0, count: shape.count)
    var offset = 0
    for linear in 0..<count {
        body(linear, offset)
        var d = shape.count - 1
        while d >= 0 {
            index[d] += 1
            offset += strides[d]
            if index[d] < shape[d] { break }
            offset -= strides[d] * shape[d]
            index[d] = 0
            d -= 1
        }
    }
}

func isRowMajor(shape: [Int], strides: [Int]) -> Bool {
    var expected = 1
    for d in stride(from: shape.count - 1, through: 0, by: -1) {
        if shape[d] != 1 && strides[d] != expected { return false }
        expected *= shape[d]
    }
    return true
}

// MARK: - Runtime

func runtimeFacts() -> [String: Any] {
    let os = ProcessInfo.processInfo.operatingSystemVersion
    return [
        "abi": Int(abiVersion),
        "os_version": "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)",
        "os_version_string": ProcessInfo.processInfo.operatingSystemVersionString,
        "device_architecture_name": AIModel.deviceArchitectureName,
        "available_compute_unit_kinds": ComputeUnitKind.availableKinds.map(kindName).sorted(),
    ]
}

@_cdecl("dnpu_runtime_info")
public func dnpu_runtime_info(_ buffer: UnsafeMutablePointer<CChar>?, _ capacity: UInt64,
                              _ length: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded { try writeJSON(runtimeFacts(), buffer, capacity, length) }
}

// MARK: - Model

final class ModelBox: @unchecked Sendable {
    let model: AIModel
    let policy: Int32
    let policyName: String
    let options: SpecializationOptions
    let source: String
    let functionNames: [String]
    let lock = NSLock()
    var openSessions = 0
    var released = false
    private var cStrings: [String: UnsafeMutablePointer<CChar>] = [:]

    init(model: AIModel, policy: Int32, policyName: String, options: SpecializationOptions, source: String) {
        self.model = model
        self.policy = policy
        self.policyName = policyName
        self.options = options
        self.source = source
        self.functionNames = model.functionNames.sorted()
    }

    deinit {
        for pointer in cStrings.values { free(pointer) }
    }

    /// A C string owned by this model, valid until the model is released.
    func cString(_ value: String) -> UnsafePointer<CChar> {
        lock.withLock {
            if let existing = cStrings[value] { return UnsafePointer(existing) }
            let copy = strdup(value)!
            cStrings[value] = copy
            return UnsafePointer(copy)
        }
    }

    func descriptor(_ function: String) throws -> InferenceFunctionDescriptor {
        guard let descriptor = model.functionDescriptor(for: function) else {
            throw BridgeError(Status.notFound, "function '\(function)' not found; have \(functionNames)")
        }
        return descriptor
    }
}

func names(_ descriptor: InferenceFunctionDescriptor, _ kind: Int32) throws -> [String] {
    switch kind {
    case ValueKind.input: descriptor.inputNames
    case ValueKind.output: descriptor.outputNames
    case ValueKind.state: descriptor.stateNames
    default: throw BridgeError(Status.invalidArgument, "value kind \(kind) is not input (0), output (1) or state (2)")
    }
}

func ndDescriptor(_ descriptor: InferenceFunctionDescriptor, _ kind: Int32, _ name: String) throws -> NDArrayDescriptor {
    let value: InferenceValue.Descriptor?
    switch kind {
    case ValueKind.input: value = descriptor.inputDescriptor(of: name)
    case ValueKind.output: value = descriptor.outputDescriptor(of: name)
    case ValueKind.state: value = descriptor.stateDescriptor(of: name)
    default: throw BridgeError(Status.invalidArgument, "value kind \(kind) is not input (0), output (1) or state (2)")
    }
    guard let value else {
        throw BridgeError(Status.notFound, "\(descriptor.name) has no value '\(name)' of kind \(kind)")
    }
    switch value {
    case .ndArray(let nd): return nd
    case .image: throw BridgeError(Status.unsupported, "'\(name)' is an image value; ABI 1 transfers NDArrays only")
    @unknown default: throw BridgeError(Status.unsupported, "'\(name)' has an unknown value kind")
    }
}

func specialization(_ policy: Int32) throws -> (SpecializationOptions, String) {
    let available = ComputeUnitKind.availableKinds
    func prefer(_ kind: ComputeUnitKind, _ name: String) throws -> (SpecializationOptions, String) {
        guard available.contains(kind) else {
            throw BridgeError(Status.unavailable, "compute unit \(kindName(kind)) is not available on this device")
        }
        return (SpecializationOptions(preferredComputeUnitKind: kind), name)
    }
    switch policy {
    case 0: return (.default, "default")
    case 1: return (.cpuOnly, "cpu-only")
    case 2: return try prefer(.cpu, "prefer-cpu")
    case 3: return try prefer(.gpu, "prefer-gpu")
    case 4: return try prefer(.neuralEngine, "prefer-neural-engine")
    default: throw BridgeError(Status.invalidArgument, "unknown compute policy \(policy)")
    }
}

@_cdecl("dnpu_model_load")
public func dnpu_model_load(_ path: UnsafePointer<CChar>?, _ policy: Int32) -> UnsafeMutableRawPointer? {
    guardedHandle {
        let path = try string(path, "path")
        let (options, policyName) = try specialization(policy)
        let url = URL(filePath: path)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory) else {
            throw BridgeError(Status.loadFailed, "no model at \(path)")
        }
        guard AIModelAsset.isValid(at: url) else {
            throw BridgeError(Status.loadFailed, "\(url.lastPathComponent) is not a valid Core AI model asset")
        }
        let loaded: (AIModel, String)
        do {
            loaded = try blocking {
                if let cached = try AIModelCache.default.model(for: url, options: options) {
                    return (cached, "cache")
                }
                let model = try await AIModel.specialize(contentsOf: url, options: options)
                return (model, "specialized")
            }
        } catch let error as BridgeError {
            throw error
        } catch {
            throw BridgeError(Status.loadFailed, "Core AI could not load \(url.lastPathComponent): \(error)")
        }
        return Registry.shared.register(
            ModelBox(model: loaded.0, policy: policy, policyName: policyName, options: options, source: loaded.1))
    }
}

@_cdecl("dnpu_model_report")
public func dnpu_model_report(_ handle: UnsafeMutableRawPointer?, _ buffer: UnsafeMutablePointer<CChar>?,
                              _ capacity: UInt64, _ length: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        let report: [String: Any] = [
            "requested_policy": box.policyName,
            "requested_allowed_kinds": box.options.allowedComputeUnitKinds.map(kindName).sorted(),
            "requested_preferred_kind": box.options.preferredComputeUnitKind.map(kindName) ?? NSNull(),
            "expect_frequent_reshapes": box.options.expectFrequentReshapes,
            "specialization_source": box.source,
            "functions": box.functionNames,
            "planned_placement": NSNull(),
            "planned_placement_note": "Core AI 27.2 exposes no public API that reports planned per-operation placement",
            "runtime": runtimeFacts(),
        ]
        return try writeJSON(report, buffer, capacity, length)
    }
}

@_cdecl("dnpu_model_function_count")
public func dnpu_model_function_count(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    var count: Int32 = -1
    let status = guarded {
        count = Int32(try Registry.shared.resolve(handle, as: ModelBox.self).functionNames.count)
        return Status.ok
    }
    return status == Status.ok ? count : -1
}

@_cdecl("dnpu_model_function_name")
public func dnpu_model_function_name(_ handle: UnsafeMutableRawPointer?, _ index: Int32) -> UnsafePointer<CChar>? {
    guardedString {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        guard box.functionNames.indices.contains(Int(index)) else {
            throw BridgeError(Status.invalidArgument, "function index \(index) outside 0..<\(box.functionNames.count)")
        }
        return box.cString(box.functionNames[Int(index)])
    }
}

@_cdecl("dnpu_model_value_count")
public func dnpu_model_value_count(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                                   _ kind: Int32) -> Int32 {
    var count: Int32 = -1
    let status = guarded {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        count = Int32(try names(box.descriptor(try string(function, "function name")), kind).count)
        return Status.ok
    }
    return status == Status.ok ? count : -1
}

@_cdecl("dnpu_model_value_name")
public func dnpu_model_value_name(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                                  _ kind: Int32, _ index: Int32) -> UnsafePointer<CChar>? {
    guardedString {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        let all = try names(box.descriptor(try string(function, "function name")), kind)
        guard all.indices.contains(Int(index)) else {
            throw BridgeError(Status.invalidArgument, "value index \(index) outside 0..<\(all.count)")
        }
        return box.cString(all[Int(index)])
    }
}

@_cdecl("dnpu_model_value_descriptor")
public func dnpu_model_value_descriptor(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                                        _ kind: Int32, _ name: UnsafePointer<CChar>?,
                                        _ scalarType: UnsafeMutablePointer<Int32>?, _ rank: UnsafeMutablePointer<Int32>?,
                                        _ shape: UnsafeMutablePointer<Int64>?, _ maxRank: Int32) -> Int32 {
    guarded {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        let nd = try ndDescriptor(box.descriptor(try string(function, "function name")), kind, try string(name, "value name"))
        guard let scalarType, let rank else { throw BridgeError(Status.invalidArgument, "null output pointer") }
        scalarType.pointee = scalarCode(nd.scalarType)
        rank.pointee = Int32(nd.rank)
        if let shape {
            for d in 0..<min(nd.rank, Int(max(0, maxRank))) {
                shape[d] = nd.shape[d] < 0 ? -1 : Int64(nd.shape[d])
            }
        }
        return Status.ok
    }
}

@_cdecl("dnpu_model_release")
public func dnpu_model_release(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guarded {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        try box.lock.withLock {
            guard box.openSessions == 0 else {
                throw BridgeError(Status.busy, "model has \(box.openSessions) open session(s)")
            }
            box.released = true
        }
        Registry.shared.unregister(handle!)
        return Status.ok
    }
}

// MARK: - Session

struct ValueRecord {
    var shape: [Int]
    var nativeStrides: [Int]
    var bytes: Int
    var rowMajor: Bool
    var copies: Int

    var json: [String: Any] {
        ["shape": shape, "native_strides_elements": nativeStrides, "bytes": bytes,
         "native_layout_row_major": rowMajor, "copies": copies]
    }
}

final class SessionBox: @unchecked Sendable {
    enum State { case idle, pending(DispatchSemaphore), waiting }

    let model: ModelBox
    let functionName: String
    let function: InferenceFunction
    let descriptor: InferenceFunctionDescriptor
    let lock = NSLock()
    var state: State = .idle
    var inputs: [String: NDArray] = [:]
    var inputRecords: [String: ValueRecord] = [:]
    var outputs: [String: NDArray] = [:]
    var outputRecords: [String: ValueRecord] = [:]
    var completion: (outputs: [String: NDArray], failure: String?)?
    var completedRuns = 0
    var failedRuns = 0

    init(model: ModelBox, functionName: String, function: InferenceFunction) {
        self.model = model
        self.functionName = functionName
        self.function = function
        self.descriptor = function.descriptor
    }
}

@_cdecl("dnpu_session_create")
public func dnpu_session_create(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    guardedHandle {
        let box = try Registry.shared.resolve(handle, as: ModelBox.self)
        let name = try string(function, "function name")
        guard box.functionNames.contains(name) else {
            throw BridgeError(Status.notFound, "function '\(name)' not found; have \(box.functionNames)")
        }
        let loaded: InferenceFunction?
        do {
            loaded = try box.model.loadFunction(named: name)
        } catch {
            throw BridgeError(Status.loadFailed, "Core AI could not load function '\(name)': \(error)")
        }
        guard let loaded else { throw BridgeError(Status.notFound, "function '\(name)' not found") }
        try box.lock.withLock {
            guard !box.released else { throw BridgeError(Status.state, "model was released") }
            box.openSessions += 1
        }
        return Registry.shared.register(SessionBox(model: box, functionName: name, function: loaded))
    }
}

@_cdecl("dnpu_session_set_input")
public func dnpu_session_set_input(_ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                   _ scalarType: Int32, _ rank: Int32, _ shape: UnsafePointer<Int64>?,
                                   _ data: UnsafeRawPointer?, _ byteCount: UInt64) -> Int32 {
    guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        let name = try string(name, "input name")
        guard session.descriptor.inputNames.contains(name) else {
            throw BridgeError(Status.notFound, "'\(session.functionName)' has no input '\(name)'; inputs are \(session.descriptor.inputNames)")
        }
        let nd = try ndDescriptor(session.descriptor, ValueKind.input, name)
        let expectedType = scalarCode(nd.scalarType)
        guard expectedType != 0 else {
            throw BridgeError(Status.unsupported, "input '\(name)' has scalar type \(nd.scalarType), which ABI 1 cannot transfer")
        }
        guard scalarType == expectedType else {
            throw BridgeError(Status.typeMismatch, "input '\(name)' expects \(scalarName(expectedType)), got \(scalarName(scalarType))")
        }
        guard Int(rank) == nd.rank else {
            throw BridgeError(Status.shapeMismatch, "input '\(name)' expects rank \(nd.rank), got \(rank)")
        }
        guard let shape else { throw BridgeError(Status.invalidArgument, "null shape") }
        let given = (0..<Int(rank)).map { Int(shape[$0]) }
        for d in 0..<nd.rank where (nd.shape[d] >= 0 && given[d] != nd.shape[d]) || given[d] <= 0 {
            throw BridgeError(Status.shapeMismatch, "input '\(name)' expects shape \(nd.shape), got \(given)")
        }
        let size = elementSize(expectedType)!
        let expectedBytes = given.reduce(1, *) * size
        guard byteCount == UInt64(expectedBytes) else {
            throw BridgeError(Status.invalidArgument, "input '\(name)' needs \(expectedBytes) bytes, got \(byteCount)")
        }
        guard let data else { throw BridgeError(Status.invalidArgument, "null data") }

        let resolved = nd.hasDynamicShape ? nd.resolvingDynamicDimensions(given) : nd
        var array = NDArray(descriptor: resolved)
        var record = ValueRecord(shape: given, nativeStrides: [], bytes: expectedBytes, rowMajor: true, copies: 1)
        var layoutError: BridgeError?
        array.mutableRawView().withUnsafeMutableBytes { base, _, strides in
            let st = (0..<strides.count).map { strides[$0] }
            record.nativeStrides = st
            record.rowMajor = isRowMajor(shape: given, strides: st)
            guard st.count == given.count else {
                layoutError = BridgeError(Status.unsupported, "input '\(name)' has \(st.count) strides for rank \(given.count)")
                return
            }
            if record.rowMajor {
                base.copyMemory(from: data, byteCount: expectedBytes)
            } else {
                forEachOffset(shape: given, strides: st) { linear, offset in
                    (base + offset * size).copyMemory(from: data + linear * size, byteCount: size)
                }
            }
        }
        if let layoutError { throw layoutError }
        if array.interleaveLayout != nil {
            throw BridgeError(Status.unsupported, "input '\(name)' uses an interleaved layout, which ABI 1 cannot fill")
        }
        try session.lock.withLock {
            if case .idle = session.state {
                session.inputs[name] = array
                session.inputRecords[name] = record
            } else {
                throw BridgeError(Status.busy, "a run is pending; wait before changing inputs")
            }
        }
        return Status.ok
    }
}

@_cdecl("dnpu_session_submit")
public func dnpu_session_submit(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        let (snapshot, done): ([String: NDArray], DispatchSemaphore) = try session.lock.withLock {
            guard case .idle = session.state else { throw BridgeError(Status.busy, "a run is already pending") }
            let missing = session.descriptor.inputNames.filter { session.inputs[$0] == nil }
            guard missing.isEmpty else { throw BridgeError(Status.state, "inputs not set: \(missing)") }
            let done = DispatchSemaphore(value: 0)
            session.state = .pending(done)
            session.completion = nil
            return (session.inputs, done)
        }
        let function = session.function
        let outputNames = session.descriptor.outputNames
        Task.detached {
            var produced: [String: NDArray] = [:]
            var failure: String?
            do {
                var results = try await function.run(inputs: snapshot)
                for name in outputNames {
                    guard let value = results.remove(name) else {
                        failure = "run produced no output '\(name)'"
                        break
                    }
                    guard let array = value.ndArray else {
                        failure = "output '\(name)' is not an NDArray"
                        break
                    }
                    produced[name] = array
                }
            } catch {
                failure = "Core AI run failed: \(error)"
            }
            session.lock.withLock { session.completion = (produced, failure) }
            done.signal()
        }
        return Status.ok
    }
}

@_cdecl("dnpu_session_wait")
public func dnpu_session_wait(_ handle: UnsafeMutableRawPointer?, _ timeoutMs: Int64) -> Int32 {
    var outcome: Int32 = -1
    let status = guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        let done: DispatchSemaphore = try session.lock.withLock {
            switch session.state {
            case .pending(let done):
                session.state = .waiting
                return done
            case .waiting:
                throw BridgeError(Status.busy, "another thread is already waiting on this session")
            case .idle:
                throw BridgeError(Status.state, "no run is pending")
            }
        }
        let result: DispatchTimeoutResult = timeoutMs < 0
            ? { done.wait(); return .success }()
            : done.wait(timeout: .now() + .milliseconds(Int(min(timeoutMs, Int64(Int32.max)))))
        if result == .timedOut {
            session.lock.withLock { session.state = .pending(done) }
            outcome = 0
            return Status.ok
        }
        let failure: String? = session.lock.withLock {
            session.state = .idle
            let completion = session.completion
            session.completion = nil
            if let failure = completion?.failure {
                session.failedRuns += 1
                session.outputs = [:]
                session.outputRecords = [:]
                return failure
            }
            session.completedRuns += 1
            session.outputs = completion?.outputs ?? [:]
            session.outputRecords = [:]
            for (name, array) in session.outputs {
                array.rawView().withUnsafeBytes { _, shape, strides in
                    let dims = (0..<shape.count).map { shape[$0] }
                    let st = (0..<strides.count).map { strides[$0] }
                    let bytes = dims.reduce(1, *) * (elementSize(scalarCode(array.scalarType)) ?? 0)
                    session.outputRecords[name] = ValueRecord(
                        shape: dims, nativeStrides: st, bytes: bytes,
                        rowMajor: isRowMajor(shape: dims, strides: st), copies: 0)
                }
            }
            return nil
        }
        if let failure { throw BridgeError(Status.executionFailed, failure) }
        outcome = 1
        return Status.ok
    }
    return status == Status.ok ? outcome : -1
}

@_cdecl("dnpu_session_output_descriptor")
public func dnpu_session_output_descriptor(_ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                           _ scalarType: UnsafeMutablePointer<Int32>?, _ rank: UnsafeMutablePointer<Int32>?,
                                           _ shape: UnsafeMutablePointer<Int64>?, _ maxRank: Int32,
                                           _ byteCount: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        let name = try string(name, "output name")
        let (array, record): (NDArray, ValueRecord) = try session.lock.withLock {
            guard case .idle = session.state else { throw BridgeError(Status.busy, "a run is pending") }
            guard let array = session.outputs[name], let record = session.outputRecords[name] else {
                throw BridgeError(Status.notFound, "no output '\(name)' from a completed run; outputs are \(session.descriptor.outputNames)")
            }
            return (array, record)
        }
        guard let scalarType, let rank, let byteCount else { throw BridgeError(Status.invalidArgument, "null output pointer") }
        scalarType.pointee = scalarCode(array.scalarType)
        rank.pointee = Int32(record.shape.count)
        byteCount.pointee = UInt64(record.bytes)
        if let shape {
            for d in 0..<min(record.shape.count, Int(max(0, maxRank))) { shape[d] = Int64(record.shape[d]) }
        }
        return Status.ok
    }
}

@_cdecl("dnpu_session_read_output")
public func dnpu_session_read_output(_ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                     _ destination: UnsafeMutableRawPointer?, _ capacity: UInt64) -> Int32 {
    guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        let name = try string(name, "output name")
        let (array, record): (NDArray, ValueRecord) = try session.lock.withLock {
            guard case .idle = session.state else { throw BridgeError(Status.busy, "a run is pending") }
            guard let array = session.outputs[name], let record = session.outputRecords[name] else {
                throw BridgeError(Status.notFound, "no output '\(name)' from a completed run")
            }
            return (array, record)
        }
        guard let size = elementSize(scalarCode(array.scalarType)) else {
            throw BridgeError(Status.unsupported, "output '\(name)' has scalar type \(array.scalarType), which ABI 1 cannot transfer")
        }
        guard array.interleaveLayout == nil else {
            throw BridgeError(Status.unsupported, "output '\(name)' uses an interleaved layout")
        }
        guard capacity >= UInt64(record.bytes) else {
            throw BridgeError(Status.bufferTooSmall, "output '\(name)' needs \(record.bytes) bytes, capacity is \(capacity)")
        }
        guard let destination else { throw BridgeError(Status.invalidArgument, "null destination") }
        array.rawView().withUnsafeBytes { base, _, _ in
            if record.rowMajor {
                destination.copyMemory(from: base, byteCount: record.bytes)
            } else {
                forEachOffset(shape: record.shape, strides: record.nativeStrides) { linear, offset in
                    (destination + linear * size).copyMemory(from: base + offset * size, byteCount: size)
                }
            }
        }
        session.lock.withLock { session.outputRecords[name]?.copies += 1 }
        return Status.ok
    }
}

@_cdecl("dnpu_session_report")
public func dnpu_session_report(_ handle: UnsafeMutableRawPointer?, _ buffer: UnsafeMutablePointer<CChar>?,
                                _ capacity: UInt64, _ length: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        let report: [String: Any] = session.lock.withLock {
            [
                "function": session.functionName,
                "completed_runs": session.completedRuns,
                "failed_runs": session.failedRuns,
                "inputs": session.inputRecords.mapValues { $0.json },
                "outputs": session.outputRecords.mapValues { $0.json },
                "ownership": [
                    "inputs": "copied from caller memory into bridge-owned NDArrays by dnpu_session_set_input",
                    "outputs": "Core AI NDArrays owned by the session until the next completed run or release; dnpu_session_read_output copies into caller memory",
                ],
            ]
        }
        return try writeJSON(report, buffer, capacity, length)
    }
}

@_cdecl("dnpu_session_release")
public func dnpu_session_release(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guarded {
        let session = try Registry.shared.resolve(handle, as: SessionBox.self)
        try session.lock.withLock {
            guard case .idle = session.state else {
                throw BridgeError(Status.busy, "a submitted run has not been observed by dnpu_session_wait")
            }
            session.inputs = [:]
            session.outputs = [:]
        }
        Registry.shared.unregister(handle!)
        session.model.lock.withLock { session.model.openSessions -= 1 }
        return Status.ok
    }
}
