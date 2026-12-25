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
//     exported entry points.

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
}

let testFlagInterleavedInput: Int32 = 1
let testFlagFailSessionOpen: Int32 = 2
let testFlagFailRun: Int32 = 4

final class SyntheticModel: ModelBackend, @unchecked Sendable {
    let inputShape: [Int]
    let flags: Int32
    let functionNames = ["main"]

    init(inputShape: [Int], flags: Int32) {
        self.inputShape = inputShape
        self.flags = flags
    }

    func valueNames(_ function: String, _ kind: Int32) throws -> [String] {
        guard function == "main" else { throw BridgeError(Status.notFound, "function '\(function)' not found; have [\"main\"]") }
        switch kind {
        case ValueKind.input: return ["x"]
        case ValueKind.output: return ["y"]
        case ValueKind.state: return []
        default: throw BridgeError(Status.invalidArgument, "value kind \(kind) is not input (0), output (1) or state (2)")
        }
    }

    func spec(interleaved: Bool) -> ValueSpec {
        ValueSpec(scalarCode: 1, shape: inputShape, interleaved: interleaved,
                  allocate: { given in NDArray(shape: given, scalarType: .float32) })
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
    let inputNames = ["x"]
    let outputNames = ["y"]

    init(model: SyntheticModel) { self.model = model }

    func inputSpec(_ name: String) throws -> ValueSpec {
        guard name == "x" else { throw BridgeError(Status.notFound, "main has no input '\(name)'") }
        return model.spec(interleaved: model.flags & testFlagInterleavedInput != 0)
    }

    func run(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        TestHook.reach(.runBegin)
        if model.flags & testFlagFailRun != 0 {
            throw BridgeError(Status.executionFailed, "synthetic run failure")
        }
        guard let x = inputs["x"] else { throw BridgeError(Status.executionFailed, "synthetic run without x") }
        var y = NDArray(shape: x.shape, scalarType: .float32)
        let plan = try Layout.plan(shape: x.shape, strides: x.strides, elementSize: 4, forWriting: false)
        let dense = UnsafeMutableRawPointer.allocate(byteCount: max(1, plan.denseBytes), alignment: 16)
        defer { dense.deallocate() }
        try readStorage(of: x) { storage in
            try Layout.copyOut(from: storage, to: dense, capacity: plan.denseBytes, plan)
        }
        let outPlan = try Layout.plan(shape: y.shape, strides: y.strides, elementSize: 4, forWriting: true)
        try writeStorage(of: &y) { storage in
            try Layout.copyIn(from: dense, sourceBytes: plan.denseBytes, to: storage, outPlan)
        }
        return ["y": y]
    }
}

/// Opens a synthetic model. input_shape may contain -1 (dynamic) dimensions.
/// flags: 1 interleaved input, 2 failing session open, 4 failing run.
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

@_cdecl("dnpu_test_session_count")
public func dnpu_test_session_count(_ model: UnsafeMutableRawPointer?, _ count: UnsafeMutablePointer<Int32>?) -> Int32 {
    guarded {
        let count = try aligned(count, "count pointer")
        count.pointee = Int32(clamping: try registry.childCount(UInt(handle: model)))
        return Status.ok
    }
}

#endif
