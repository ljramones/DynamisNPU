// Pure self-test of the bridge's Foundation-only parts: checked arithmetic,
// layout planning and strided copies (F2, F7), the handle table (F1, F4)
// and the policy table. Compiled by native/build.sh together with
// Status.swift, HandleTable.swift, Layout.swift and Policy.swift; links no
// Core AI and loads no model. Prints one line per expectation.

import Foundation

nonisolated(unsafe) var failures = 0
nonisolated(unsafe) var passed = 0

func expect(_ condition: Bool, _ what: String) {
    if condition {
        passed += 1
        print("ok - \(what)")
    } else {
        failures += 1
        print("FAIL - \(what)")
    }
}

func code(_ body: () throws -> Void) -> Int32 {
    do {
        try body()
        return Status.ok
    } catch let e as BridgeError {
        return e.code
    } catch {
        return -1
    }
}

func message(_ body: () throws -> Void) -> String {
    do {
        try body()
        return ""
    } catch let e as BridgeError {
        return e.message
    } catch {
        return "\(error)"
    }
}

// MARK: - Checked arithmetic and element counts (F2)

expect(code { _ = try Checked.multiply(Int.max / 2, 3, "x") } == Status.invalidArgument, "checked multiply overflow is typed")
expect(message { _ = try Checked.multiply(Int.max / 2, 3, "x") }.contains("overflows"), "overflow message names it")
expect(code { _ = try Checked.add(Int.max, 1, "x") } == Status.invalidArgument, "checked add overflow is typed")
expect(code { _ = try Layout.elementCount([1 << 40, 1 << 40]) } == Status.invalidArgument, "2^40 x 2^40 elements: typed")
expect(code { _ = try Layout.elementCount([Int.max, 2]) } == Status.invalidArgument, "Int.max x 2 elements: typed")
expect(code { _ = try Layout.elementCount([2, 0, 3]) } == Status.shapeMismatch, "zero dimension refused for inputs")
expect((try? Layout.elementCount([2, 0, 3], allowZero: true)) == 0, "zero dimension allowed for outputs")
expect(code { _ = try Layout.elementCount([2, -1]) } == Status.shapeMismatch, "negative dimension refused")
expect((try? Layout.elementCount([])) == 1, "rank 0 has one element")
expect(code { _ = try Layout.plan(shape: [1 << 31, 1 << 31], strides: [1 << 31, 1], elementSize: 4, forWriting: true) }
       == Status.invalidArgument, "byte count overflow with a fitting element count: typed")

// MARK: - Layout plans (F7: validated before any write)

func plan(_ shape: [Int], _ strides: [Int], write: Bool = true, size: Int = 4) -> LayoutPlan? {
    try? Layout.plan(shape: shape, strides: strides, elementSize: size, forWriting: write)
}

if let p = plan([2, 3], [3, 1]) {
    expect(p.rowMajor && p.denseBytes == 24 && p.extentBytes == 24, "row-major [2,3]: dense 24, extent 24")
} else { expect(false, "row-major plan") }
if let p = plan([2, 3], [1, 2]) {
    expect(!p.rowMajor && p.denseBytes == 24 && p.extentBytes == 24, "transposed [2,3] strides [1,2]: extent 24")
} else { expect(false, "transposed plan") }
if let p = plan([2, 3], [4, 1]) {
    expect(!p.rowMajor && p.extentBytes == 28, "padded rows [2,3] strides [4,1]: extent 28")
} else { expect(false, "padded plan") }
expect(code { _ = try Layout.plan(shape: [2, 3], strides: [3, -1], elementSize: 4, forWriting: true) } == Status.unsupported,
       "negative stride refused")
expect(code { _ = try Layout.plan(shape: [2, 3], strides: [0, 1], elementSize: 4, forWriting: true) } == Status.unsupported,
       "zero stride on a written dimension refused (aliasing)")
expect(plan([2, 3], [0, 1], write: false) != nil, "zero stride allowed when reading (broadcast)")
expect(code { _ = try Layout.plan(shape: [2, 3], strides: [1], elementSize: 4, forWriting: true) } == Status.unsupported,
       "stride count mismatch refused")
expect(code { _ = try Layout.plan(shape: [3], strides: [Int.max / 2], elementSize: 4, forWriting: true) }
       == Status.invalidArgument, "offset span overflow is typed")
expect(code { _ = try Layout.plan(shape: [2], strides: [Int.max / 4], elementSize: 8, forWriting: true) }
       == Status.invalidArgument, "extent overflow is typed")
if let p = plan([1, 4], [Int.max, 1]) {
    expect(p.strides == [0, 1] && p.extentBytes == 16, "unit dimension with a huge stride is normalised, not walked")
} else { expect(false, "unit dimension plan") }
if let p = plan([], []) {
    expect(p.elementCount == 1 && p.extentBytes == 4, "rank-0 plan")
} else { expect(false, "rank-0 plan") }
expect(code { try Layout.requireFits(plan([2, 3], [4, 1])!, storageBytes: 24, "input") } == Status.unsupported,
       "extent larger than storage refused")
expect(code { _ = try Layout.plan(shape: [2], strides: [1], elementSize: 0, forWriting: true) } == Status.unsupported,
       "zero element size refused")

// MARK: - Strided copies

func offsets(_ p: LayoutPlan) -> [Int] {
    var out: [Int] = []
    Layout.forEachOffset(p) { _, offset in out.append(offset) }
    return out
}
expect(offsets(plan([2, 3], [1, 2])!) == [0, 2, 4, 1, 3, 5], "transposed walk visits [0,2,4,1,3,5]")
expect(offsets(plan([2, 3], [4, 1])!) == [0, 1, 2, 4, 5, 6], "padded walk skips the padding element")
expect(offsets(plan([2, 1, 3], [3, 999_999, 1])!) == [0, 1, 2, 3, 4, 5], "unit dimension stride ignored in the walk")

func roundTrip(_ shape: [Int], _ strides: [Int], storageElements: Int) -> (Bool, [Float]) {
    let p = plan(shape, strides)!
    let source: [Float] = (0..<p.elementCount).map { Float($0) + 0.5 }
    var storage = [Float](repeating: -7, count: storageElements)
    var back = [Float](repeating: 0, count: p.elementCount)
    let ok = (try? storage.withUnsafeMutableBytes { s in
        try source.withUnsafeBytes { src in
            try Layout.copyIn(from: src.baseAddress!, sourceBytes: p.denseBytes, to: s, p)
        }
    }) != nil && (try? storage.withUnsafeBytes { s in
        try back.withUnsafeMutableBytes { dst in
            try Layout.copyOut(from: s, to: dst.baseAddress!, capacity: p.denseBytes, p)
        }
    }) != nil
    return (ok && back == source, storage)
}
let (transposedOK, transposed) = roundTrip([2, 3], [1, 2], storageElements: 6)
expect(transposedOK && transposed == [0.5, 3.5, 1.5, 4.5, 2.5, 5.5], "transposed copy-in places each element, copy-out restores")
let (paddedOK, padded) = roundTrip([2, 3], [4, 1], storageElements: 8)
expect(paddedOK && padded[3] == -7 && padded[7] == -7, "padded copy leaves padding untouched")

do {
    let p = plan([2, 3], [4, 1])!
    var storage = [Float](repeating: -7, count: 6)   // 24 bytes; the plan addresses 28
    let source = [Float](repeating: 1, count: 6)
    let status = code {
        try storage.withUnsafeMutableBytes { s in
            try source.withUnsafeBytes { src in try Layout.copyIn(from: src.baseAddress!, sourceBytes: 24, to: s, p) }
        }
    }
    expect(status == Status.unsupported && storage.allSatisfy { $0 == -7 }, "short storage refused before any write")
    let wrongSize = code {
        try storage.withUnsafeMutableBytes { s in
            try source.withUnsafeBytes { src in try Layout.copyIn(from: src.baseAddress!, sourceBytes: 20, to: s, p) }
        }
    }
    expect(wrongSize == Status.invalidArgument && storage.allSatisfy { $0 == -7 }, "source size mismatch refused before any write")
    var small = [Float](repeating: 0, count: 2)
    let tooSmall = code {
        try storage.withUnsafeBytes { s in
            try small.withUnsafeMutableBytes { d in try Layout.copyOut(from: s, to: d.baseAddress!, capacity: 8, p) }
        }
    }
    expect(tooSmall == Status.bufferTooSmall, "small destination refused")
}

// MARK: - Handle table (F1, F4)

final class Thing {}

final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    func increment() { lock.withLock { count += 1 } }
    var value: Int { lock.withLock { count } }
}
let table = HandleTable()
do {
    let model = try table.register(.model, Thing())
    let a = try table.register(.session, Thing(), parent: model)
    let b = try table.register(.session, Thing(), parent: model)
    expect((try? table.childCount(model)) == 2, "two sessions counted on the model")
    expect(code { _ = try table.remove(model, .model) { _ in } } == Status.busy, "model removal refused with sessions open")
    expect(code { _ = try table.remove(a, .session) { _ in } } == Status.ok, "session A removed")
    expect(code { _ = try table.remove(a, .session) { _ in } } == Status.state, "A removed again: STATE")
    expect((try? table.childCount(model)) == 1, "count fell exactly once")
    let c = try table.register(.session, Thing(), parent: model)
    expect(c != a && (c & 0xffff_ffff) == (a & 0xffff_ffff), "C reuses A's slot under a new generation")
    expect(code { _ = try table.remove(a, .session) { _ in } } == Status.state, "stale A cannot remove C")
    expect(code { _ = try table.remove(b, .model) { _ in } } == Status.invalidArgument, "wrong kind refused")
    expect(code { _ = try table.remove(0, .session) { _ in } } == Status.invalidArgument, "null handle refused")
    expect(code { _ = try table.remove(0xdead_0000_0001, .session) { _ in } } == Status.state, "forged handle is STATE")
    let (_, lease) = try table.acquire(b, .session, as: Thing.self)
    expect(code { _ = try table.remove(b, .session) { _ in } } == Status.busy, "leased session removal is BUSY")
    table.relinquish(lease)
    expect(code { _ = try table.remove(b, .session) { _ in throw BridgeError(Status.busy, "check") } } == Status.busy,
           "a failing check leaves the handle in place")
    expect((try? table.childCount(model)) == 2, "failed removals do not touch the count")
    expect(code { _ = try table.remove(b, .session) { _ in } } == Status.ok, "B removed")
    expect(code { _ = try table.remove(c, .session) { _ in } } == Status.ok, "C removed")
    expect(code { _ = try table.remove(model, .model) { _ in } } == Status.ok, "model removed once empty")
    expect(table.census().live == 0 && table.census().leases == 0, "census empty")
} catch {
    expect(false, "handle table sequence threw \(error)")
}

do {
    let iterations = 5000
    var bad = 0
    for _ in 0..<iterations {
        let model = try table.register(.model, Thing())
        let a = try table.register(.session, Thing(), parent: model)
        let b = try table.register(.session, Thing(), parent: model)
        let wins = Counter()
        DispatchQueue.concurrentPerform(iterations: 4) { _ in
            if (try? table.remove(a, .session) { _ in }) != nil { wins.increment() }
        }
        if wins.value != 1 || (try? table.childCount(model)) != 1 { bad += 1 }
        _ = try table.remove(b, .session) { _ in }
        _ = try table.remove(model, .model) { _ in }
    }
    expect(bad == 0, "\(iterations) x 4 concurrent removals: exactly one wins, count consistent (\(bad) violations)")
    expect(table.census().live == 0, "no handle leaked under concurrency")
} catch {
    expect(false, "concurrent removal threw \(error)")
}

// MARK: - Policy table

for (c, name, restriction, fallback) in [(Int32(0), "default", "none", true), (1, "cpu-only", "cpu-only", false),
                                         (2, "prefer-cpu", "none", true), (3, "prefer-gpu", "none", true),
                                         (4, "prefer-neural-engine", "none", true)] {
    let d = try? PolicyTable.decide(c)
    expect(d?.name == name && d?.enforcedRestriction == restriction && d?.fallbackPermitted == fallback,
           "policy \(c) is \(name), restriction \(restriction), fallback \(fallback)")
}
expect(code { _ = try PolicyTable.decide(5) } == Status.policyRefused, "exclude-gpu refused")
expect(code { _ = try PolicyTable.decide(6) } == Status.policyRefused, "require-neural-engine refused")
expect(code { _ = try PolicyTable.decide(7) } == Status.invalidArgument, "unknown policy is INVALID_ARGUMENT")
expect(code { _ = try PolicyTable.decide(-1) } == Status.invalidArgument, "negative policy is INVALID_ARGUMENT")

// MARK: - Status plumbing

expect(guarded { throw BridgeError(Status.busy, "x") } == Status.busy && lastStatus() == Status.busy,
       "guarded maps a thrown error to its status")
expect(String(cString: lastErrorMessage()) == "x", "message recorded on this thread")
expect(guarded { Status.ok } == Status.ok && lastStatus() == Status.ok && String(cString: lastErrorMessage()).isEmpty,
       "success clears status and message")

print("# bridge_selftest: \(passed) passed, \(failures) failed")
exit(failures == 0 ? 0 : 1)
