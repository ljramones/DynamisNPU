// DynamisNPU bridge: implements native/include/dynamis_npu.h (ABI 2).
//
// Every exported function runs inside `guarded`, which converts thrown
// BridgeErrors into status codes, and every call on a handle holds a lease
// from the handle table for its duration. Nothing here traps on caller input.
//
// Lifecycle (F1, F4): see HandleTable.swift. Layout validation (F2, F7): see
// Layout.swift. Policies: see Policy.swift. The Core AI specifics live in
// CoreAIBackend.swift behind the two backend protocols below, so the same
// entry points can be exercised offline by the test-hook build.

import CoreAI
import Foundation

let registry = HandleTable()

// MARK: - Backends

/// One value of a function as the bridge needs it: transfer type, declared
/// shape (negative = dynamic), whether Core AI declares an interleaved layout,
/// and how to allocate storage for a concrete shape.
struct ValueSpec: Sendable {
    let scalarCode: Int32
    let shape: [Int]
    let interleaved: Bool
    let allocate: @Sendable ([Int]) throws -> NDArray
}

protocol ModelBackend: AnyObject, Sendable {
    var functionNames: [String] { get }
    func valueNames(_ function: String, _ kind: Int32) throws -> [String]
    func valueSpec(_ function: String, _ kind: Int32, _ name: String) throws -> ValueSpec
    func reportFields() -> [String: Any]
    func openFunction(_ name: String) throws -> any FunctionBackend
}

protocol FunctionBackend: AnyObject, Sendable {
    var inputNames: [String] { get }
    var outputNames: [String] { get }
    func inputSpec(_ name: String) throws -> ValueSpec
    /// Runs once. Returns exactly the declared outputs or throws BridgeError.
    func run(_ inputs: [String: NDArray]) async throws -> [String: NDArray]
}

enum ValueKind {
    static let input: Int32 = 0
    static let output: Int32 = 1
    static let state: Int32 = 2

    static func check(_ kind: Int32) throws {
        guard (0...2).contains(kind) else {
            throw BridgeError(Status.invalidArgument, "value kind \(kind) is not input (0), output (1) or state (2)")
        }
    }
}

// MARK: - Model and session objects

final class ModelBox: @unchecked Sendable {
    let backend: any ModelBackend
    let policy: PolicyDecision
    private let lock = NSLock()
    private var cStrings: [String: UnsafeMutablePointer<CChar>] = [:]

    init(backend: any ModelBackend, policy: PolicyDecision) {
        self.backend = backend
        self.policy = policy
    }

    deinit {
        for pointer in cStrings.values { free(pointer) }
    }

    /// A C string owned by this model, valid until the model is released.
    func cString(_ value: String) throws -> UnsafePointer<CChar> {
        try lock.withLock {
            if let existing = cStrings[value] { return UnsafePointer(existing) }
            guard let copy = strdup(try exportable(value)) else { throw BridgeError(Status.unavailable, "out of memory") }
            cStrings[value] = copy
            return UnsafePointer(copy)
        }
    }

    func report() -> [String: Any] {
        var report = backend.reportFields()
        report["requested_policy"] = policy.name
        report["enforced_restriction"] = policy.enforcedRestriction
        report["fallback_permitted"] = policy.fallbackPermitted
        report["functions"] = backend.functionNames
        report["planned_placement"] = NSNull()
        report["planned_placement_note"] = "Core AI 27.2 exposes no public API that reports planned per-operation placement"
        report["observed_placement"] = "unknown"
        report["observed_placement_note"] =
            "Core AI 27.2 reports no per-invocation placement; the bridge records no observation, so placement is unknown"
        report["runtime"] = runtimeFacts()
        return report
    }
}

struct ValueRecord {
    var shape: [Int]
    var nativeStrides: [Int]
    var bytes: Int
    var rowMajor: Bool
    var copies: Int
    var plan: LayoutPlan?
    /// N2.4: size of the NDArray's storage, which may exceed the dense payload (padding).
    var storageBytes: Int = -1
    /// N2.4: bytes this bridge copied for this value (input: the one copy in; output: every read).
    var bytesCopied: Int = 0
    /// N2.4: who allocated the native storage: "bridge" (set_input) or "runtime" (a run's result).
    var storageOwner: String

    var json: [String: Any] {
        // ABI 2 keys first, unchanged; the N2 keys are additive and informational.
        ["shape": shape, "native_strides_elements": nativeStrides, "bytes": bytes,
         "native_layout_row_major": rowMajor, "copies": copies,
         "native_strides_bytes": plan.map { $0.byteStrides } ?? NSNull(),
         "native_byte_offset": plan.map { $0.byteOffset } ?? NSNull(),
         "layout_extent_bytes": plan.map { $0.extentBytes } ?? NSNull(),
         "native_storage_bytes": storageBytes, "bytes_copied": bytesCopied, "storage_owner": storageOwner]
    }
}

final class SessionBox: @unchecked Sendable {
    enum State { case idle, pending(DispatchSemaphore), waiting }

    /// Keeps the model object alive for the session's life. The model's
    /// handle is protected by the table's child count, not by this reference.
    let model: ModelBox
    let functionName: String
    let function: any FunctionBackend
    let lock = NSLock()
    var state: State = .idle
    var inputs: [String: NDArray] = [:]
    var inputRecords: [String: ValueRecord] = [:]
    var outputs: [String: NDArray] = [:]
    var outputRecords: [String: ValueRecord] = [:]
    var completion: (outputs: [String: NDArray], failure: String?)?
    var completedRuns = 0
    var failedRuns = 0
    /// Counts result publications: every completed await, success or
    /// failure, replaces the outputs and increments it (review finding R4).
    /// A read whose copy finishes after a newer result was published is
    /// charged here, never to the newer result's record.
    var resultSerial = 0
    var replacedResultCopies = 0
    /// N2.4 session totals, kept across value replacement so a ledger can be reconciled.
    var inputWrites = 0
    var inputBytesCopied = 0
    /// N2.4: every input array this bridge obtained from the provider, kept or discarded after a
    /// refusal, and the storage bytes the provider gave it. No other native buffer is allocated on
    /// the copy paths: copyIn and copyOut move bytes directly between caller memory and storage.
    var inputStorageAllocations = 0
    var inputStorageBytesAllocated = 0
    var inputStorageAllocationsDiscarded = 0
    var outputReads = 0
    var outputBytesCopied = 0
    var replacedResultBytesCopied = 0

    init(model: ModelBox, functionName: String, function: any FunctionBackend) {
        self.model = model
        self.functionName = functionName
        self.function = function
    }

    var isIdle: Bool {
        if case .idle = state { return true }
        return false
    }
}

// MARK: - Runtime

func libraryImagePath() -> String? {
    var info = Dl_info()
    guard dladdr(#dsohandle, &info) != 0, let name = info.dli_fname else { return nil }
    return String(cString: name)
}

func runtimeFacts() -> [String: Any] {
    let os = ProcessInfo.processInfo.operatingSystemVersion
    return [
        "abi": Int(abiVersion),
        "features": Feature.names(Feature.provided),
        "library_path": libraryImagePath() ?? NSNull(),
        "os_version": "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)",
        "os_version_string": ProcessInfo.processInfo.operatingSystemVersionString,
        "device_architecture_name": AIModel.deviceArchitectureName,
        "available_compute_unit_kinds": ComputeUnitKind.availableKinds.map(kindName).sorted(),
        "policies": PolicyTable.report,
    ]
}

@_cdecl("dnpu_abi")
public func dnpu_abi() -> UInt32 { abiVersion }

@_cdecl("dnpu_error")
public func dnpu_error() -> UnsafePointer<CChar> { lastErrorMessage() }

@_cdecl("dnpu_last_status")
public func dnpu_last_status() -> Int32 { lastStatus() }

@_cdecl("dnpu_negotiate")
public func dnpu_negotiate(_ abi: UInt32, _ required: UInt64, _ libraryAbi: UnsafeMutablePointer<UInt32>?,
                           _ libraryFeatures: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let abiOut = try alignedIfPresent(libraryAbi, "library_abi pointer")
        let featuresOut = try alignedIfPresent(libraryFeatures, "library_features pointer")
        abiOut?.pointee = abiVersion
        featuresOut?.pointee = Feature.provided
        guard abi == abiVersion else {
            throw BridgeError(Status.abiMismatch, "caller requires ABI \(abi); this library implements ABI \(abiVersion)")
        }
        let missing = required & ~Feature.provided
        guard missing == 0 else {
            let known = Feature.names(missing)
            let unknown = missing & ~Feature.named.reduce(UInt64(0)) { $0 | $1.0 }
            throw BridgeError(Status.abiMismatch, "library lacks required features \(known)"
                              + (unknown != 0 ? " and unknown bits 0x\(String(unknown, radix: 16))" : ""))
        }
        return Status.ok
    }
}

@_cdecl("dnpu_runtime_info")
public func dnpu_runtime_info(_ buffer: UnsafeMutablePointer<CChar>?, _ capacity: UInt64,
                              _ length: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded { try writeJSON(runtimeFacts(), buffer, capacity, length) }
}

// MARK: - Model

@_cdecl("dnpu_model_open")
public func dnpu_model_open(_ path: UnsafePointer<CChar>?, _ policy: Int32,
                            _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> Int32 {
    guarded {
        let out = try aligned(out, "model out-pointer")
        out.pointee = nil
        let path = try string(path, "path")
        let decision = try PolicyTable.decide(policy)   // refusals happen here, before Core AI
        let backend = try CoreAIModelBackend.load(path: path, decision: decision)
        let raw = try registry.register(.model, ModelBox(backend: backend, policy: decision))
        out.pointee = .handle(raw)
        return Status.ok
    }
}

@_cdecl("dnpu_model_report")
public func dnpu_model_report(_ handle: UnsafeMutableRawPointer?, _ buffer: UnsafeMutablePointer<CChar>?,
                              _ capacity: UInt64, _ length: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
            try writeJSON(box.report(), buffer, capacity, length)
        }
    }
}

@_cdecl("dnpu_model_count_functions")
public func dnpu_model_count_functions(_ handle: UnsafeMutableRawPointer?, _ count: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let count = try aligned(count, "count pointer")
        count.pointee = -1
        try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
            count.pointee = Int32(clamping: box.backend.functionNames.count)
        }
        return Status.ok
    }
}

@_cdecl("dnpu_model_get_function_name")
public func dnpu_model_get_function_name(_ handle: UnsafeMutableRawPointer?, _ index: Int32,
                                         _ name: UnsafeMutablePointer<UnsafePointer<CChar>?>?) -> Int32 {
    guarded {
        let name = try aligned(name, "name out-pointer")
        name.pointee = nil
        try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
            let all = box.backend.functionNames
            guard all.indices.contains(Int(index)) else {
                throw BridgeError(Status.invalidArgument, "function index \(index) outside 0..<\(all.count)")
            }
            name.pointee = try box.cString(all[Int(index)])
        }
        return Status.ok
    }
}

@_cdecl("dnpu_model_count_values")
public func dnpu_model_count_values(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                                    _ kind: Int32, _ count: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let count = try aligned(count, "count pointer")
        count.pointee = -1
        let function = try decodedName(function, "function name")
        try ValueKind.check(kind)
        try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
            count.pointee = Int32(clamping: try box.backend.valueNames(function, kind).count)
        }
        return Status.ok
    }
}

@_cdecl("dnpu_model_get_value_name")
public func dnpu_model_get_value_name(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                                      _ kind: Int32, _ index: Int32,
                                      _ name: UnsafeMutablePointer<UnsafePointer<CChar>?>?) -> Int32 {
    guarded {
        let name = try aligned(name, "name out-pointer")
        name.pointee = nil
        let function = try decodedName(function, "function name")
        try ValueKind.check(kind)
        try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
            let all = try box.backend.valueNames(function, kind)
            guard all.indices.contains(Int(index)) else {
                throw BridgeError(Status.invalidArgument, "value index \(index) outside 0..<\(all.count)")
            }
            name.pointee = try box.cString(all[Int(index)])
        }
        return Status.ok
    }
}

@_cdecl("dnpu_model_value_descriptor")
public func dnpu_model_value_descriptor(_ handle: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                                        _ kind: Int32, _ name: UnsafePointer<CChar>?,
                                        _ scalarType: UnsafeMutablePointer<Int32>?, _ rank: UnsafeMutablePointer<Int32>?,
                                        _ shape: UnsafeMutablePointer<Int64>?, _ maxRank: Int32) -> Int32 {
    guarded {
        let scalarType = try aligned(scalarType, "scalar_type pointer")
        let rank = try aligned(rank, "rank pointer")
        let shape = try alignedIfPresent(shape, "shape pointer")
        let function = try decodedName(function, "function name")
        let name = try decodedName(name, "value name")
        try ValueKind.check(kind)
        return try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
            let spec = try box.backend.valueSpec(function, kind, name)
            scalarType.pointee = spec.scalarCode
            rank.pointee = Int32(clamping: spec.shape.count)
            if let shape {
                for d in 0..<min(spec.shape.count, Int(max(0, maxRank))) {
                    shape[d] = spec.shape[d] < 0 ? -1 : Int64(spec.shape[d])
                }
            }
            return Status.ok
        }
    }
}

@_cdecl("dnpu_model_release")
public func dnpu_model_release(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guarded {
        let removed = try registry.remove(UInt(handle: handle), .model) { _ in }
        withExtendedLifetime(removed) {}   // dropped here, after the table lock
        return Status.ok
    }
}

// MARK: - Session

/// Opens a session through the model's backend. Shared by the Core AI path and
/// the test-hook build, so session accounting has one implementation.
func openSession(_ model: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                 _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) throws -> Int32 {
    let out = try aligned(out, "session out-pointer")
    out.pointee = nil
    let name = try decodedName(function, "function name")
    let modelRaw = UInt(handle: model)
    let raw = try registry.withLease(modelRaw, .model, as: ModelBox.self) { box in
        let backend = try box.backend.openFunction(name)   // may block (loads the function)
        TestHook.reach(.sessionOpenBeforeRegister)
        // The lease keeps the model from being released; registration and the
        // child count rise together under the table lock.
        return try registry.register(.session, SessionBox(model: box, functionName: name, function: backend),
                                     parent: modelRaw)
    }
    out.pointee = .handle(raw)
    return Status.ok
}

@_cdecl("dnpu_session_open")
public func dnpu_session_open(_ model: UnsafeMutableRawPointer?, _ function: UnsafePointer<CChar>?,
                              _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> Int32 {
    guarded { try openSession(model, function, out) }
}

@_cdecl("dnpu_session_set_input")
public func dnpu_session_set_input(_ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                   _ scalarType: Int32, _ rank: Int32, _ shape: UnsafePointer<Int64>?,
                                   _ data: UnsafeRawPointer?, _ byteCount: UInt64) -> Int32 {
    guarded {
        try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
            let name = try decodedName(name, "input name")
            guard session.function.inputNames.contains(name) else {
                throw BridgeError(Status.notFound,
                                  "'\(session.functionName)' has no input '\(name)'; inputs are \(session.function.inputNames)")
            }
            let spec = try session.function.inputSpec(name)
            guard spec.scalarCode != 0, let size = elementSize(spec.scalarCode) else {
                throw BridgeError(Status.unsupported, "input '\(name)' has a scalar type ABI 2 cannot transfer")
            }
            guard scalarType == spec.scalarCode else {
                throw BridgeError(Status.typeMismatch,
                                  "input '\(name)' expects \(scalarName(spec.scalarCode)), got \(scalarName(scalarType))")
            }
            guard Int(rank) == spec.shape.count else {
                throw BridgeError(Status.shapeMismatch, "input '\(name)' expects rank \(spec.shape.count), got \(rank)")
            }
            let shapePointer = try aligned(shape, "shape")
            let given = (0..<spec.shape.count).map { Int(shapePointer[$0]) }
            for d in 0..<spec.shape.count where given[d] <= 0 || (spec.shape[d] >= 0 && given[d] != spec.shape[d]) {
                throw BridgeError(Status.shapeMismatch, "input '\(name)' expects shape \(spec.shape), got \(given)")
            }
            // Checked sizes (F2): an overflowing dynamic shape is a typed error.
            let count = try Layout.elementCount(given)
            let expectedBytes = try Checked.multiply(count, size, "byte count of input '\(name)'")
            guard byteCount == UInt64(expectedBytes) else {
                throw BridgeError(Status.invalidArgument, "input '\(name)' needs \(expectedBytes) bytes, got \(byteCount)")
            }
            guard let data else { throw BridgeError(Status.invalidArgument, "null data") }
            // Interleaved layouts are refused before any allocation or write (F7).
            guard !spec.interleaved else {
                throw BridgeError(Status.unsupported, "input '\(name)' uses an interleaved layout, which ABI 2 cannot fill")
            }
            try session.lock.withLock {
                guard session.isIdle else { throw BridgeError(Status.busy, "a run is pending; wait before changing inputs") }
            }
            TestHook.reach(.setInputBeforeWrite)

            var array = try spec.allocate(given)
            let allocatedBytes = try readStorage(of: array) { $0.count }
            var kept = false
            session.lock.withLock {
                session.inputStorageAllocations += 1
                session.inputStorageBytesAllocated += allocatedBytes
            }
            // An array refused below is released when this call returns: the discard is counted.
            defer {
                if !kept { session.lock.withLock { session.inputStorageAllocationsDiscarded += 1 } }
            }
            try TestHook.afterInputAllocation(name: name)
            guard array.interleaveLayout == nil else {
                throw BridgeError(Status.unsupported, "input '\(name)' storage is interleaved, which ABI 2 cannot fill")
            }
            let strides = array.strides
            let plan = try Layout.plan(shape: given, elementStrides: strides, elementSize: size, forWriting: true)
            var storageBytes = 0
            try writeStorage(of: &array) { storage in
                storageBytes = storage.count
                try Layout.copyIn(from: data, sourceBytes: expectedBytes, to: storage, plan)
                TestHook.afterInputCopy(name: name, storage: storage, plan: plan)
            }
            let record = ValueRecord(shape: given, nativeStrides: strides, bytes: expectedBytes,
                                     rowMajor: plan.rowMajor, copies: 1, plan: plan, storageBytes: storageBytes,
                                     bytesCopied: expectedBytes, storageOwner: "bridge")
            try session.lock.withLock {
                guard session.isIdle else { throw BridgeError(Status.busy, "a run is pending; wait before changing inputs") }
                session.inputs[name] = array
                session.inputRecords[name] = record
                session.inputWrites += 1
                session.inputBytesCopied += expectedBytes
                kept = true
            }
            return Status.ok
        }
    }
}

/// The array's whole storage as a mutable buffer whose count is the storage
/// size Core AI allocated, so a layout extent can be checked against it.
func writeStorage(of array: inout NDArray, _ body: (UnsafeMutableRawBufferPointer) throws -> Void) throws {
    var bytes = array.mutableRawView().mutableBytes
    try bytes.withUnsafeMutableBytes { (buffer: UnsafeMutableRawBufferPointer) throws in
        try body(buffer)
    }
}

func readStorage<R>(of array: NDArray, _ body: (UnsafeRawBufferPointer) throws -> R) throws -> R {
    let bytes = array.rawView().bytes
    return try bytes.withUnsafeBytes { (buffer: UnsafeRawBufferPointer) throws in
        try body(buffer)
    }
}

@_cdecl("dnpu_session_submit")
public func dnpu_session_submit(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guarded {
        try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
            let (snapshot, done): ([String: NDArray], DispatchSemaphore) = try session.lock.withLock {
                guard session.isIdle else { throw BridgeError(Status.busy, "a run is already pending") }
                let missing = session.function.inputNames.filter { session.inputs[$0] == nil }
                guard missing.isEmpty else { throw BridgeError(Status.state, "inputs not set: \(missing)") }
                let done = DispatchSemaphore(value: 0)
                session.state = .pending(done)
                session.completion = nil
                return (TestHook.submittedInputs(session.inputs), done)
            }
            let function = session.function
            // The task keeps the session object and the input arrays alive until
            // it completes. The handle cannot be released before an await
            // observes completion, because release requires the idle state.
            Task.detached {
                var produced: [String: NDArray] = [:]
                var failure: String?
                do {
                    produced = try await function.run(snapshot)
                } catch let error as BridgeError {
                    failure = error.message
                } catch {
                    failure = "Core AI run failed: \(error)"
                }
                session.lock.withLock { session.completion = (produced, failure) }
                done.signal()
            }
            return Status.ok
        }
    }
}

@_cdecl("dnpu_session_await")
public func dnpu_session_await(_ handle: UnsafeMutableRawPointer?, _ timeoutMs: Int64,
                               _ completed: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let completed = try aligned(completed, "completed pointer")
        completed.pointee = 0
        // The lease is held for the whole wait, so release returns BUSY meanwhile.
        return try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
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
                return Status.ok
            }
            completed.pointee = 1
            let failure: String? = session.lock.withLock {
                session.state = .idle
                let completion = session.completion
                session.completion = nil
                session.resultSerial += 1
                session.outputs = [:]
                session.outputRecords = [:]
                if let failure = completion?.failure {
                    session.failedRuns += 1
                    return failure
                }
                session.completedRuns += 1
                session.outputs = completion?.outputs ?? [:]
                for (name, array) in session.outputs {
                    let dims = array.shape
                    let strides = array.strides
                    let plan = elementSize(scalarCode(array.scalarType)).flatMap {
                        try? Layout.plan(shape: dims, elementStrides: strides, elementSize: $0, forWriting: false)
                    }
                    // A layout larger than its storage is still described as in N1 and refused by
                    // dnpu_session_read_output (Layout.requireFits) before any byte is read.
                    let storageBytes = (try? readStorage(of: array) { $0.count }) ?? -1
                    session.outputRecords[name] = ValueRecord(
                        shape: dims, nativeStrides: strides, bytes: plan?.denseBytes ?? -1,
                        rowMajor: plan?.rowMajor ?? false, copies: 0, plan: plan, storageBytes: storageBytes,
                        storageOwner: "runtime")
                }
                return nil
            }
            if let failure { throw BridgeError(Status.executionFailed, failure) }
            return Status.ok
        }
    }
}

@_cdecl("dnpu_session_output_descriptor")
public func dnpu_session_output_descriptor(_ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                           _ scalarType: UnsafeMutablePointer<Int32>?, _ rank: UnsafeMutablePointer<Int32>?,
                                           _ shape: UnsafeMutablePointer<Int64>?, _ maxRank: Int32,
                                           _ byteCount: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        let scalarType = try aligned(scalarType, "scalar_type pointer")
        let rank = try aligned(rank, "rank pointer")
        let byteCount = try aligned(byteCount, "byte_count pointer")
        let shape = try alignedIfPresent(shape, "shape pointer")
        let name = try decodedName(name, "output name")
        return try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
            let (array, record): (NDArray, ValueRecord) = try session.lock.withLock {
                guard session.isIdle else { throw BridgeError(Status.busy, "a run is pending") }
                guard let array = session.outputs[name], let record = session.outputRecords[name] else {
                    throw BridgeError(Status.notFound,
                                      "no output '\(name)' from a completed run; outputs are \(session.function.outputNames)")
                }
                return (array, record)
            }
            guard record.bytes >= 0 else {
                throw BridgeError(Status.unsupported, "output '\(name)' has a type or layout ABI 2 cannot transfer")
            }
            scalarType.pointee = scalarCode(array.scalarType)
            rank.pointee = Int32(clamping: record.shape.count)
            byteCount.pointee = UInt64(record.bytes)
            if let shape {
                for d in 0..<min(record.shape.count, Int(max(0, maxRank))) { shape[d] = Int64(record.shape[d]) }
            }
            return Status.ok
        }
    }
}

@_cdecl("dnpu_session_read_output")
public func dnpu_session_read_output(_ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
                                     _ destination: UnsafeMutableRawPointer?, _ capacity: UInt64) -> Int32 {
    guarded {
        let name = try decodedName(name, "output name")
        return try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
            TestHook.reach(.readOutputBegin)
            // One snapshot under the session lock: the array, its record and
            // the result it belongs to. The copy below reads that array, which
            // the snapshot keeps alive, so it yields exactly one result even
            // if a newer one is published meanwhile.
            let (array, record, serial): (NDArray, ValueRecord, Int) = try session.lock.withLock {
                guard session.isIdle else { throw BridgeError(Status.busy, "a run is pending") }
                guard let array = session.outputs[name], let record = session.outputRecords[name] else {
                    throw BridgeError(Status.notFound, "no output '\(name)' from a completed run")
                }
                return (array, record, session.resultSerial)
            }
            guard let plan = record.plan else {
                throw BridgeError(Status.unsupported, "output '\(name)' has a type or layout ABI 2 cannot transfer")
            }
            guard array.interleaveLayout == nil else {
                throw BridgeError(Status.unsupported, "output '\(name)' uses an interleaved layout")
            }
            let limit = Int(clamping: capacity)
            guard limit >= plan.denseBytes else {
                throw BridgeError(Status.bufferTooSmall, "output '\(name)' needs \(plan.denseBytes) bytes, capacity is \(capacity)")
            }
            guard let destination else { throw BridgeError(Status.invalidArgument, "null destination") }
            try readStorage(of: array) { storage in
                try Layout.copyOut(from: storage, to: destination, capacity: limit, plan)
                TestHook.afterOutputCopy(name: name, storage: storage, destination: destination, plan: plan)
            }
            TestHook.reach(.readOutputBeforeAccount)
            session.lock.withLock {
                session.outputReads += 1
                session.outputBytesCopied += plan.denseBytes
                if session.resultSerial == serial {
                    session.outputRecords[name]?.copies += 1
                    session.outputRecords[name]?.bytesCopied += plan.denseBytes
                } else {
                    // R4: the result this copy came from has been replaced;
                    // never charge the copy to the newer result.
                    session.replacedResultCopies += 1
                    session.replacedResultBytesCopied += plan.denseBytes
                }
            }
            return Status.ok
        }
    }
}

@_cdecl("dnpu_session_report")
public func dnpu_session_report(_ handle: UnsafeMutableRawPointer?, _ buffer: UnsafeMutablePointer<CChar>?,
                                _ capacity: UInt64, _ length: UnsafeMutablePointer<UInt64>?) -> Int32 {
    guarded {
        try registry.withLease(UInt(handle: handle), .session, as: SessionBox.self) { session in
            let report: [String: Any] = session.lock.withLock {
                [
                    "function": session.functionName,
                    "completed_runs": session.completedRuns,
                    "failed_runs": session.failedRuns,
                    "result_serial": session.resultSerial,
                    "copies_of_replaced_results": session.replacedResultCopies,
                    "bytes_copied_from_replaced_results": session.replacedResultBytesCopied,
                    "input_writes": session.inputWrites,
                    "input_bytes_copied": session.inputBytesCopied,
                    "input_storage_allocations": session.inputStorageAllocations,
                    "input_storage_bytes_allocated": session.inputStorageBytesAllocated,
                    "input_storage_allocations_discarded": session.inputStorageAllocationsDiscarded,
                    "output_reads": session.outputReads,
                    "output_bytes_copied": session.outputBytesCopied,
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
}

@_cdecl("dnpu_session_release")
public func dnpu_session_release(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guarded {
        let removed = try registry.remove(UInt(handle: handle), .session) { object in
            guard let session = object as? SessionBox else {
                throw BridgeError(Status.invalidArgument, "session handle does not hold a session")
            }
            try session.lock.withLock {
                guard session.isIdle else {
                    throw BridgeError(Status.busy, "a submitted run has not been observed by dnpu_session_await")
                }
            }
        }
        withExtendedLifetime(removed) {}   // inputs and outputs are freed here, after the table lock
        return Status.ok
    }
}
