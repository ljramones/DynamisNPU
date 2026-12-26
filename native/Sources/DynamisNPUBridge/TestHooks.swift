// Deterministic test hooks and synthetic backends.
//
// In the production library (no DNPU_TEST_HOOKS) this file defines only an
// empty, inlined TestHook.reach, and no dnpu_test_* symbol is exported.
//
// The test-hook library (built with -D DNPU_TEST_HOOKS, never packaged) adds:
//   - gates: a thread reaching an armed hook point parks until released, so a
//     test can hold a call at a known point and race another call against it;
//   - a synthetic model whose function "main" copies input "x" (float32, any
//     declared shape, dynamic dimensions allowed) to output "y". It allocates
//     NDArrays but loads, specializes and runs no Core AI model, so lifecycle,
//     validation and concurrency are exercised offline through the real
//     exported entry points. With flag 8 it has two inputs, "x" and "w", of the
//     same shape, and y = x + w;
//   - per-model counters of input writes (allocations by dnpu_session_set_input)
//     and backend runs, and a one-shot native refusal of one input's next write,
//     so a test can count writes and submissions and inject a partial failure;
//   - N2 transport hooks (TransportHooks.swift): a spec-driven transport model
//     whose bindings have chosen types, shapes and native strides, observation
//     of the bytes a session's input NDArray holds, injection of output storage,
//     and planted transfer faults that prove the byte detectors detect.
//
// Production keeps four call sites into this file: reach, afterInputCopy,
// submittedInputs and afterOutputCopy. Without DNPU_TEST_HOOKS each is an empty
// inline (submittedInputs returns its argument), so the production library
// contains no fault code and exports no dnpu_test_* symbol.

import CoreAI
import Foundation

enum TestHookPoint: Int32, Sendable {
    case sessionOpenBeforeRegister = 1
    case setInputBeforeWrite = 2
    case runBegin = 3
    /// dnpu_session_read_output, after its lease and before it snapshots the result.
    case readOutputBegin = 4
    /// dnpu_session_read_output, after the copy and before the copy is accounted.
    case readOutputBeforeAccount = 5
}

#if !DNPU_TEST_HOOKS

enum TestHook {
    @inline(__always) static func reach(_ point: TestHookPoint) {}
    @inline(__always) static func afterInputCopy(name: String, storage: UnsafeMutableRawBufferPointer, plan: LayoutPlan) {}
    @inline(__always) static func afterInputAllocation(name: String) throws {}
    @inline(__always) static func submittedInputs(_ inputs: [String: NDArray]) -> [String: NDArray] { inputs }
    @inline(__always) static func afterOutputCopy(name: String, storage: UnsafeRawBufferPointer,
                                                  destination: UnsafeMutableRawPointer, plan: LayoutPlan) {}
}

#else

final class GateState: @unchecked Sendable {
    let condition = NSCondition()
    var armed: Set<Int32> = []
    var parked: [Int32: Int] = [:]
    var released: Set<Int32> = []
}

enum TestHook {
    static let gates = GateState()

    static func reach(_ point: TestHookPoint) {
        let g = gates
        g.condition.lock()
        defer { g.condition.unlock() }
        guard g.armed.contains(point.rawValue) else { return }
        g.armed.remove(point.rawValue)   // one-shot: only the first arrival parks
        g.parked[point.rawValue, default: 0] += 1
        g.condition.broadcast()
        while !g.released.contains(point.rawValue) {
            g.condition.wait()
        }
        g.released.remove(point.rawValue)
        g.parked[point.rawValue, default: 1] -= 1
        g.condition.broadcast()
    }

    static func afterInputCopy(name: String, storage: UnsafeMutableRawBufferPointer, plan: LayoutPlan) {
        if let fault = PlantedFaults.take(.input, name) { FaultPlant.applyToInput(fault, storage, plan) }
    }

    /// A planted refusal after allocation (fault kind 7): the storage just obtained is discarded.
    static func afterInputAllocation(name: String) throws {
        if PlantedFaults.takeRefusal(name) != nil {
            throw BridgeError(Status.invalidArgument, "planted refusal after input '\(name)' storage was allocated")
        }
    }

    static func submittedInputs(_ inputs: [String: NDArray]) -> [String: NDArray] {
        guard let fault = PlantedFaults.takeBinding(.input), let a = inputs[fault.name], let b = inputs[fault.other] else {
            return inputs
        }
        var swapped = inputs
        swapped[fault.name] = b
        swapped[fault.other] = a
        return swapped
    }

    static func afterOutputCopy(name: String, storage: UnsafeRawBufferPointer, destination: UnsafeMutableRawPointer,
                                plan: LayoutPlan) {
        if let fault = PlantedFaults.take(.output, name) { FaultPlant.applyToOutput(fault, storage, destination, plan) }
    }
}

let testFlagInterleavedInput: Int32 = 1
let testFlagFailSessionOpen: Int32 = 2
let testFlagFailRun: Int32 = 4
let testFlagTwoInputs: Int32 = 8

final class SyntheticModel: ModelBackend, @unchecked Sendable {
    let inputShape: [Int]
    let flags: Int32
    let functionNames = ["main"]
    let inputNames: [String]
    private let counterLock = NSLock()
    private var writes = 0
    private var runs = 0
    private var failNextWrite: Set<String> = []

    init(inputShape: [Int], flags: Int32) {
        self.inputShape = inputShape
        self.flags = flags
        self.inputNames = flags & testFlagTwoInputs != 0 ? ["x", "w"] : ["x"]
    }

    func countWrite() { counterLock.withLock { writes += 1 } }
    func countRun() -> Int { counterLock.withLock { runs += 1; return runs } }
    func counters() -> (writes: Int, runs: Int) { counterLock.withLock { (writes, runs) } }
    func armWriteFailure(_ name: String) { counterLock.withLock { _ = failNextWrite.insert(name) } }
    /// True once after armWriteFailure(name): that write is then refused natively (as an interleaved layout).
    func takeWriteFailure(_ name: String) -> Bool { counterLock.withLock { failNextWrite.remove(name) != nil } }

    func valueNames(_ function: String, _ kind: Int32) throws -> [String] {
        guard function == "main" else { throw BridgeError(Status.notFound, "function '\(function)' not found; have [\"main\"]") }
        switch kind {
        case ValueKind.input: return inputNames
        case ValueKind.output: return ["y"]
        case ValueKind.state: return []
        default: throw BridgeError(Status.invalidArgument, "value kind \(kind) is not input (0), output (1) or state (2)")
        }
    }

    func spec(interleaved: Bool, countWrites: Bool = false) -> ValueSpec {
        ValueSpec(scalarCode: 1, shape: inputShape, interleaved: interleaved,
                  allocate: { [self] given in
                      if countWrites && self.flags & 32 != 0 && given.reduce(1, *) > 1 {
                          throw BridgeError(Status.unavailable, "synthetic one-element allocation budget exhausted")
                      }
                      if countWrites { self.countWrite() }
                      return NDArray(shape: given, scalarType: .float32)
                  })
    }

    func valueSpec(_ function: String, _ kind: Int32, _ name: String) throws -> ValueSpec {
        let names = try valueNames(function, kind)
        guard names.contains(name) else { throw BridgeError(Status.notFound, "main has no value '\(name)' of kind \(kind)") }
        return spec(interleaved: kind == ValueKind.input && flags & testFlagInterleavedInput != 0)
    }

    func reportFields() -> [String: Any] {
        ["backend": "synthetic-test", "permitted_kinds": ["cpu"], "preferred_kind": NSNull(),
         "specialization_source": "synthetic"]
    }

    func openFunction(_ name: String) throws -> any FunctionBackend {
        guard name == "main" else { throw BridgeError(Status.notFound, "function '\(name)' not found; have [\"main\"]") }
        if flags & testFlagFailSessionOpen != 0 {
            throw BridgeError(Status.loadFailed, "synthetic function load failure")
        }
        return SyntheticFunction(model: self)
    }
}

final class SyntheticFunction: FunctionBackend, @unchecked Sendable {
    let model: SyntheticModel
    let inputNames: [String]
    let outputNames = ["y"]

    init(model: SyntheticModel) {
        self.model = model
        self.inputNames = model.inputNames
    }

    func inputSpec(_ name: String) throws -> ValueSpec {
        guard inputNames.contains(name) else { throw BridgeError(Status.notFound, "main has no input '\(name)'") }
        let refuse = model.takeWriteFailure(name)
        return model.spec(interleaved: refuse || model.flags & testFlagInterleavedInput != 0, countWrites: true)
    }

    func run(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        TestHook.reach(.runBegin)
        let invocation = model.countRun()
        if model.flags & testFlagFailRun != 0 || (model.flags & 16 != 0 && invocation == 2) {
            throw BridgeError(Status.executionFailed, "synthetic run failure")
        }
        guard let x = inputs["x"] else { throw BridgeError(Status.executionFailed, "synthetic run without x") }
        var y = NDArray(shape: x.shape, scalarType: .float32)
        let plan = try Layout.plan(shape: x.shape, elementStrides: x.strides, elementSize: 4, forWriting: false)
        let dense = UnsafeMutableRawPointer.allocate(byteCount: max(1, plan.denseBytes), alignment: 16)
        defer { dense.deallocate() }
        try readStorage(of: x) { storage in
            try Layout.copyOut(from: storage, to: dense, capacity: plan.denseBytes, plan)
        }
        if inputNames.contains("w") {
            guard let w = inputs["w"], w.shape == x.shape else {
                throw BridgeError(Status.executionFailed, "synthetic run without a matching w")
            }
            let wPlan = try Layout.plan(shape: w.shape, elementStrides: w.strides, elementSize: 4, forWriting: false)
            let wDense = UnsafeMutableRawPointer.allocate(byteCount: max(1, wPlan.denseBytes), alignment: 16)
            defer { wDense.deallocate() }
            try readStorage(of: w) { storage in
                try Layout.copyOut(from: storage, to: wDense, capacity: wPlan.denseBytes, wPlan)
            }
            let n = plan.denseBytes / 4
            let a = dense.bindMemory(to: Float.self, capacity: n)
            let b = wDense.bindMemory(to: Float.self, capacity: n)
            for i in 0..<n { a[i] += b[i] }
        }
        let outPlan = try Layout.plan(shape: y.shape, elementStrides: y.strides, elementSize: 4, forWriting: true)
        try writeStorage(of: &y) { storage in
            try Layout.copyIn(from: dense, sourceBytes: plan.denseBytes, to: storage, outPlan)
        }
        return ["y": y]
    }
}

/// Opens a synthetic model. input_shape may contain -1 (dynamic) dimensions.
/// flags: 1 interleaved input, 2 failing session open, 4 failing run, 8 two inputs x and w (y = x + w).
@_cdecl("dnpu_test_model_open")
public func dnpu_test_model_open(_ rank: Int32, _ shape: UnsafePointer<Int64>?, _ flags: Int32,
                                 _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> Int32 {
    guarded {
        let out = try aligned(out, "model out-pointer")
        out.pointee = nil
        guard (0...8).contains(rank) else { throw BridgeError(Status.invalidArgument, "rank \(rank)") }
        var dims: [Int] = []
        if rank > 0 {
            let shape = try aligned(shape, "shape")
            dims = (0..<Int(rank)).map { Int(shape[$0]) }
        }
        let decision = try PolicyTable.decide(1)
        let raw = try registry.register(.model, ModelBox(backend: SyntheticModel(inputShape: dims, flags: flags),
                                                          policy: decision))
        out.pointee = .handle(raw)
        return Status.ok
    }
}

@_cdecl("dnpu_test_arm")
public func dnpu_test_arm(_ point: Int32) -> Int32 {
    guarded {
        guard TestHookPoint(rawValue: point) != nil else { throw BridgeError(Status.invalidArgument, "hook point \(point)") }
        let g = TestHook.gates
        g.condition.lock()
        g.armed.insert(point)
        g.released.remove(point)
        g.condition.unlock()
        return Status.ok
    }
}

/// DNPU_OK once a thread is parked at the point, DNPU_ERR_BUSY on timeout.
@_cdecl("dnpu_test_await_parked")
public func dnpu_test_await_parked(_ point: Int32, _ timeoutMs: Int64) -> Int32 {
    guarded {
        let g = TestHook.gates
        let deadline = Date(timeIntervalSinceNow: Double(max(0, timeoutMs)) / 1000)
        g.condition.lock()
        defer { g.condition.unlock() }
        while g.parked[point, default: 0] == 0 {
            if !g.condition.wait(until: deadline) {
                throw BridgeError(Status.busy, "no thread parked at hook point \(point) within \(timeoutMs) ms")
            }
        }
        return Status.ok
    }
}

@_cdecl("dnpu_test_release")
public func dnpu_test_release(_ point: Int32) -> Int32 {
    guarded {
        let g = TestHook.gates
        g.condition.lock()
        g.armed.remove(point)
        if g.parked[point, default: 0] > 0 { g.released.insert(point) }
        g.condition.broadcast()
        g.condition.unlock()
        return Status.ok
    }
}

@_cdecl("dnpu_test_census")
public func dnpu_test_census(_ live: UnsafeMutablePointer<Int64>?, _ leases: UnsafeMutablePointer<Int64>?) -> Int32 {
    guarded {
        let live = try aligned(live, "live pointer")
        let leases = try aligned(leases, "leases pointer")
        let census = registry.census()
        live.pointee = Int64(census.live)
        leases.pointee = Int64(census.leases)
        return Status.ok
    }
}

/// Raises every free slot's generation, and that of slots created later, to at
/// least generation_floor; a positive capacity also caps the table's slots.
@_cdecl("dnpu_test_handle_seed")
public func dnpu_test_handle_seed(_ generationFloor: UInt32, _ capacity: Int64) -> Int32 {
    guarded {
        try registry.testSeed(generationFloor: generationFloor, capacity: capacity > 0 ? Int(capacity) : nil)
        return Status.ok
    }
}

@_cdecl("dnpu_test_handle_stats")
public func dnpu_test_handle_stats(_ live: UnsafeMutablePointer<Int64>?, _ leases: UnsafeMutablePointer<Int64>?,
                                   _ retired: UnsafeMutablePointer<Int64>?, _ slots: UnsafeMutablePointer<Int64>?) -> Int32 {
    guarded {
        let live = try aligned(live, "live pointer")
        let leases = try aligned(leases, "leases pointer")
        let retired = try aligned(retired, "retired pointer")
        let slots = try aligned(slots, "slots pointer")
        let stats = registry.stats()
        live.pointee = Int64(stats.live)
        leases.pointee = Int64(stats.leases)
        retired.pointee = Int64(stats.retired)
        slots.pointee = Int64(stats.slots)
        return Status.ok
    }
}

func syntheticModel(_ handle: UnsafeMutableRawPointer?) throws -> SyntheticModel {
    try registry.withLease(UInt(handle: handle), .model, as: ModelBox.self) { box in
        guard let model = box.backend as? SyntheticModel else {
            throw BridgeError(Status.invalidArgument, "not a synthetic model")
        }
        return model
    }
}

/// The synthetic model's input writes (allocations by dnpu_session_set_input) and backend runs so far.
@_cdecl("dnpu_test_model_counters")
public func dnpu_test_model_counters(_ model: UnsafeMutableRawPointer?, _ writes: UnsafeMutablePointer<Int64>?,
                                     _ runs: UnsafeMutablePointer<Int64>?) -> Int32 {
    guarded {
        let writes = try aligned(writes, "writes pointer")
        let runs = try aligned(runs, "runs pointer")
        let counters = try syntheticModel(model).counters()
        writes.pointee = Int64(counters.writes)
        runs.pointee = Int64(counters.runs)
        return Status.ok
    }
}

/// The next dnpu_session_set_input of the named input on any session of this synthetic model is refused
/// natively with DNPU_ERR_UNSUPPORTED before it writes (once).
@_cdecl("dnpu_test_fail_next_input_write")
public func dnpu_test_fail_next_input_write(_ model: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?) -> Int32 {
    guarded {
        let name = try string(name, "input name")
        let synthetic = try syntheticModel(model)
        guard synthetic.inputNames.contains(name) else {
            throw BridgeError(Status.notFound, "synthetic model has no input '\(name)'")
        }
        synthetic.armWriteFailure(name)
        return Status.ok
    }
}

@_cdecl("dnpu_test_session_count")
public func dnpu_test_session_count(_ model: UnsafeMutableRawPointer?, _ count: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let count = try aligned(count, "count pointer")
        count.pointee = Int32(clamping: try registry.childCount(UInt(handle: model)))
        return Status.ok
    }
}

#endif
