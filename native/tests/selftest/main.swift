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
expect(code { _ = try Layout.plan(shape: [1 << 31, 1 << 31], elementStrides: [1 << 31, 1], elementSize: 4, forWriting: true) }
       == Status.invalidArgument, "byte count overflow with a fitting element count: typed")

// MARK: - Layout plans (F7: validated before any write)

func plan(_ shape: [Int], _ strides: [Int], write: Bool = true, size: Int = 4) -> LayoutPlan? {
    try? Layout.plan(shape: shape, elementStrides: strides, elementSize: size, forWriting: write)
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
expect(code { _ = try Layout.plan(shape: [2, 3], elementStrides: [3, -1], elementSize: 4, forWriting: true) } == Status.unsupported,
       "negative stride refused")
expect(code { _ = try Layout.plan(shape: [2, 3], elementStrides: [0, 1], elementSize: 4, forWriting: true) } == Status.unsupported,
       "zero stride on a written dimension refused (aliasing)")
expect(plan([2, 3], [0, 1], write: false) != nil, "zero stride allowed when reading (broadcast)")
expect(code { _ = try Layout.plan(shape: [2, 3], elementStrides: [1], elementSize: 4, forWriting: true) } == Status.unsupported,
       "stride count mismatch refused")
expect(code { _ = try Layout.plan(shape: [3], elementStrides: [Int.max / 2], elementSize: 4, forWriting: true) }
       == Status.invalidArgument, "offset span overflow is typed")
expect(code { _ = try Layout.plan(shape: [2], elementStrides: [Int.max / 4], elementSize: 8, forWriting: true) }
       == Status.invalidArgument, "extent overflow is typed")
if let p = plan([1, 4], [Int.max, 1]) {
    expect(p.byteStrides == [0, 4] && p.elementStrides == [Int.max, 1] && p.extentBytes == 16,
           "unit dimension with a huge stride is not converted or walked; the platform value is kept for reports")
} else { expect(false, "unit dimension plan") }
if let p = plan([], []) {
    expect(p.elementCount == 1 && p.extentBytes == 4, "rank-0 plan")
} else { expect(false, "rank-0 plan") }
expect(code { try Layout.requireFits(plan([2, 3], [4, 1])!, storageBytes: 24, "input") } == Status.unsupported,
       "extent larger than storage refused")
expect(code { _ = try Layout.plan(shape: [2], elementStrides: [1], elementSize: 0, forWriting: true) } == Status.unsupported,
       "zero element size refused")

// MARK: - N2.1: byte strides, converted once; the extent formula

if let p = plan([2, 3], [3, 1]) {
    expect(p.elementStrides == [3, 1] && p.byteStrides == [12, 4], "N2.1: element strides [3,1] of float32 are byte strides [12,4]")
} else { expect(false, "N2.1 conversion plan") }
if let p = plan([2, 3], [3, 1], size: 2) {
    expect(p.byteStrides == [6, 2] && p.extentBytes == 12, "N2.1: the conversion uses the element width (16-bit: [6,2], extent 12)")
} else { expect(false, "N2.1 16-bit plan") }
if let p = plan([2, 3], [3, 1], size: 8) {
    expect(p.byteStrides == [24, 8] && p.extentBytes == 48, "N2.1: 64-bit element strides [3,1] are byte strides [24,8]")
} else { expect(false, "N2.1 64-bit plan") }
do {
    // extent = offset + width + sum((extent - 1) * byteStride) = 8 + 4 + 1*16 + 2*4 = 36
    let p = try Layout.plan(shape: [2, 3], elementStrides: [4, 1], elementSize: 4, forWriting: true, byteOffset: 8)
    expect(p.extentBytes == 36 && p.denseBytes == 24 && !p.rowMajor,
           "N2.1: extent formula with a byte offset: 8 + 4 + 16 + 8 = 36; dense size 24 computed independently")
    expect(offsets(p) == [2, 3, 4, 6, 7, 8], "N2.1: the walk starts at the byte offset")
} catch { expect(false, "N2.1 offset plan: \(error)") }
do {
    let p = try Layout.plan(shape: [2, 3], elementStrides: [3, 1], elementSize: 4, forWriting: true, byteOffset: 4)
    expect(!p.rowMajor, "N2.1: a dense layout at a nonzero offset is not taken as the row-major fast path")
} catch { expect(false, "N2.1 offset dense plan: \(error)") }
expect(code { _ = try Layout.plan(shape: [2], elementStrides: [1], elementSize: 4, forWriting: true, byteOffset: -4) }
       == Status.unsupported, "N2.1: negative byte offset refused")
if let p = plan([2, 0, 3], [3, 3, 1], write: false) {
    expect(p.elementCount == 0 && p.denseBytes == 0 && p.extentBytes == 0, "N2.1: an empty (readable) view addresses nothing")
    expect(offsets(p).isEmpty, "N2.1: an empty view is never walked")
} else { expect(false, "N2.1 empty plan") }
expect(code { _ = try Layout.plan(shape: [2, 0, 3], elementStrides: [3, 3, 1], elementSize: 4, forWriting: true) }
       == Status.shapeMismatch, "N2.1: an empty input is refused (inputs need positive dimensions)")

// N2.3: overflow is typed at every stage of the computation.
for (shape, strides, size, offset, stage) in [
    ([1 << 32, 1 << 32], [1, 1], 4, 0, "element count"),
    ([1 << 31, 1 << 31], [1 << 31, 1], 4, 0, "dense byte count"),
    ([2, 3], [Int.max / 2, 1], 4, 0, "element-to-byte stride conversion"),
    ([4], [Int.max / 8], 4, 0, "span of one dimension (byte stride 2^62 - 4 fits, 3 x it does not)"),
    ([2, 2, 2], [Int.max / 8, Int.max / 8, Int.max / 8], 4, 0, "sum of spans (each span fits)"),
    // Offsets are multiples of the element size, so the overflow (not the alignment rule) is what refuses them:
    // 2^63 - 4 + 4 overflows; 2^63 - 8 + 4 fits and the span of 8 then overflows.
    ([2], [1], 4, Int.max - 3, "offset plus element width"),
    ([3], [1], 4, Int.max - 7, "offset plus span"),
] as [([Int], [Int], Int, Int, String)] {
    let status = code {
        _ = try Layout.plan(shape: shape, elementStrides: strides, elementSize: size, forWriting: false, byteOffset: offset)
    }
    expect(status == Status.invalidArgument, "N2.3: overflow in the \(stage) is typed (INVALID_ARGUMENT)")
}

// MARK: - Strided copies

/// Element offsets of the production walk: its byte offsets divided by the element size.
func offsets(_ p: LayoutPlan) -> [Int] {
    var out: [Int] = []
    Layout.forEachByteOffset(p) { _, byte in out.append(byte / p.elementSize) }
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

// MARK: - R5: a writable layout must be provably free of overlap

let sentinel: UInt32 = 0xA5A5_A5A5

/// Plans and copies coordinate-coded elements into sentinel-filled storage
/// as dnpu_session_set_input does, returning the status and the storage.
func writeAttempt(_ shape: [Int], _ strides: [Int], storageElements: Int) -> (Int32, [UInt32]) {
    let count = shape.reduce(1, *)
    let source: [UInt32] = (0..<count).map { UInt32(0x1000_0000 + $0) }
    var storage = [UInt32](repeating: sentinel, count: storageElements)
    let status = code {
        let p = try Layout.plan(shape: shape, elementStrides: strides, elementSize: 4, forWriting: true)
        try storage.withUnsafeMutableBytes { s in
            try source.withUnsafeBytes { src in
                try Layout.copyIn(from: src.baseAddress!, sourceBytes: count * 4, to: s, p)
            }
        }
    }
    return (status, storage)
}

/// Independent reference, not the production walker: element offsets from
/// explicit row-major coordinates, ignoring unit dimensions.
func referenceOffsets(_ shape: [Int], _ strides: [Int]) -> [Int] {
    let count = shape.reduce(1, *)
    return (0..<count).map { linear in
        var rest = linear, offset = 0
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            let i = rest % shape[d]
            rest /= shape[d]
            if shape[d] > 1 { offset += i * strides[d] }
        }
        return offset
    }
}

for (shape, strides, what) in [([2, 2], [1, 1], "[2,2] strides [1,1]: offsets 0,1,1,2"),
                               ([2, 3, 2], [3, 1, 2], "rank-3 [2,3,2] strides [3,1,2]: (0,0,1) and (0,2,0) both reach offset 2"),
                               ([3, 2], [2, 2], "[3,2] strides [2,2]: equal strides on two written dimensions"),
                               ([2, 2], [0, 1], "[2,2] strides [0,1]: zero stride on a written dimension"),
                               ([2, 2], [2, -1], "[2,2] strides [2,-1]: negative stride"),
                               ([2, 3], [3, 2], "conservative exclusion: [2,3] strides [3,2] (offsets 0,2,4,3,5,7 happen to be distinct)")] {
    let (status, storage) = writeAttempt(shape, strides, storageElements: 16)
    expect(status == Status.unsupported && storage.allSatisfy { $0 == sentinel },
           "R5: writable layout refused before any write, sentinels intact: \(what)")
}
expect(message { _ = try Layout.plan(shape: [2, 2], elementStrides: [1, 1], elementSize: 4, forWriting: true) }
       .contains("could share storage"), "R5: the refusal says why")
expect(plan([2, 2], [1, 1], write: false) != nil, "R5: an overlapping layout stays readable (reading an element twice is harmless)")
do {
    let (status, storage) = writeAttempt([2, 3], [Int.max / 2, 1], storageElements: 16)
    expect(status == Status.invalidArgument && storage.allSatisfy { $0 == sentinel },
           "R5: a writable layout whose offsets overflow is typed, sentinels intact")
}
for (shape, strides, storage, what) in [([2, 3], [3, 1], 6, "dense"), ([2, 3], [4, 1], 8, "padded rows"),
                                        ([2, 3], [1, 2], 6, "transposed"), ([2, 3, 4], [1, 2, 6], 24, "rank-3 permuted"),
                                        ([1, 4], [Int.max, 1], 4, "unit dimension with a huge stride"),
                                        ([2, 1, 3], [3, 999_999, 1], 6, "inner unit dimension"),
                                        ([4], [2], 8, "strided vector"), ([], [], 1, "rank 0")] {
    let (status, out) = writeAttempt(shape, strides, storageElements: storage)
    let expected = referenceOffsets(shape, strides)
    var model = [UInt32](repeating: sentinel, count: storage)
    for (linear, offset) in expected.enumerated() { model[offset] = UInt32(0x1000_0000 + linear) }
    expect(status == Status.ok && Set(expected).count == expected.count && out == model,
           "R5: \(what) layout accepted; every element at its reference offset, padding untouched")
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

// MARK: - R3: a slot's last generation retires it

func slotOf(_ raw: UInt) -> UInt { raw & 0xffff_ffff }
do {
    let small = HandleTable(capacity: 3, firstGeneration: UInt32.max - 1)
    let model = try small.register(.model, Thing())
    let s1 = try small.register(.session, Thing(), parent: model)
    expect(s1 >> 32 == UInt(UInt32.max - 1), "R3: a table can start near the generation limit (test seam)")
    _ = try small.remove(s1, .session) { _ in }
    let s2 = try small.register(.session, Thing(), parent: model)
    expect(slotOf(s2) == slotOf(s1) && s2 >> 32 == UInt(UInt32.max), "R3: last valid reuse at generation 2^32-1")
    _ = try small.remove(s2, .session) { _ in }
    expect(small.stats().retired == 1, "R3: releasing the last generation retires the slot")
    expect(code { _ = try small.remove(s2, .session) { _ in } } == Status.state
           && code { _ = try small.remove(s1, .session) { _ in } } == Status.state,
           "R3: duplicate and stale releases of the retired slot are STATE")
    expect((try? small.childCount(model)) == 0, "R3: the parent count fell once")
    let s3 = try small.register(.session, Thing(), parent: model)
    expect(slotOf(s3) != slotOf(s2), "R3: the retired slot is never reissued; another slot is allocated")
    expect(code { _ = try small.register(.session, Thing(), parent: model) } == Status.unavailable,
           "R3: exhaustion (capacity 3: one live model, one retired, one live session) is UNAVAILABLE")
    expect(message { _ = try small.register(.model, Thing()) }.contains("retired"), "R3: the exhaustion message counts retired slots")
    expect((try? small.childCount(model)) == 1, "R3: a failed registration leaves the parent count alone")
    _ = try small.remove(s3, .session) { _ in }
    _ = try small.remove(model, .model) { _ in }
    let again = try small.register(.model, Thing())
    expect(again >> 32 == UInt(UInt32.max), "R3: a freed slot at the last generation is still issued once")
    _ = try small.remove(again, .model) { _ in }
    let stats = small.stats()
    expect(stats.live == 0 && stats.leases == 0 && stats.retired == 2 && stats.slots == 3,
           "R3: final state: nothing live, two slots retired, three slots in all")
} catch {
    expect(false, "R3 sequence threw \(error)")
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

// MARK: - N2 corrections, finding A: exact names across the C ABI

func decoded(_ bytes: [UInt8]) -> (Int32, String?) {
    var result: String?
    let status = code {
        result = try (bytes + [0]).withUnsafeBufferPointer { buffer in
            try buffer.baseAddress!.withMemoryRebound(to: CChar.self, capacity: buffer.count) {
                try decodedName($0, "input name")
            }
        }
    }
    return (status, result)
}

expect(decoded(Array("x".utf8)) == (Status.ok, "x"), "an ASCII name decodes unchanged")
expect(decoded(Array("Résumé-λ_\u{1F600}".utf8)) == (Status.ok, "Résumé-λ_\u{1F600}"),
       "a valid non-ASCII name decodes unchanged")
expect(decoded(Array("X".utf8)).1 != "x", "decoding keeps case")
expect(decoded(Array(" x\t".utf8)) == (Status.ok, " x\t"), "decoding trims nothing")
expect(decoded([0x78, 0xFF]).0 == Status.invalidArgument, "an invalid UTF-8 byte is INVALID_ARGUMENT, not U+FFFD")
expect(decoded([0x78, 0xC3]).0 == Status.invalidArgument, "a truncated UTF-8 sequence is INVALID_ARGUMENT")
expect(decoded([0xED, 0xA0, 0x80]).0 == Status.invalidArgument, "an encoded surrogate (CESU) is INVALID_ARGUMENT")
expect(decoded([0xC0, 0xAF]).0 == Status.invalidArgument, "an overlong encoding is INVALID_ARGUMENT")
expect(code { _ = try decodedName(nil, "input name") } == Status.invalidArgument, "a null name is INVALID_ARGUMENT")
expect((try? exportable("y")) == "y", "a declared name without U+0000 is exported unchanged")
expect(code { _ = try exportable("y\u{0}suffix") } == Status.unsupported,
       "a declared name containing U+0000 is UNSUPPORTED, never truncated")
expect(code { _ = try exportable("\u{0}") } == Status.unsupported, "a declared name of U+0000 alone is UNSUPPORTED")

// MARK: - N2 carryover 1: the layout rule cases shared with the Java boundary

/// Runs src/test/resources/n2/layout-cases.tsv (the path is the first argument) through
/// Layout.plan and Layout.requireFits, the native side of the rule. LayoutRuleConsistencyTest
/// runs the same rows through TensorView. A missing table is a failure, never a skip.
func sharedLayoutCases(_ path: String?) {
    guard let path, let text = try? String(contentsOfFile: path, encoding: .utf8) else {
        expect(false, "N2 shared layout cases: table not given or unreadable (\(path ?? "no argument"))")
        return
    }
    let names: [String: Int32] = ["OK": Status.ok, "INVALID_ARGUMENT": Status.invalidArgument,
                                  "UNSUPPORTED": Status.unsupported, "SHAPE_MISMATCH": Status.shapeMismatch]
    func ints(_ field: String) -> [Int] { field == "-" ? [] : field.split(separator: ",").map { Int($0)! } }
    var rows = 0
    for line in text.split(separator: "\n", omittingEmptySubsequences: true) where !line.hasPrefix("#") {
        let f = line.split(separator: "\t", omittingEmptySubsequences: false).map(String.init)
        guard f.count == 9, let width = Int(f[3]), let offset = Int(f[4]), let expected = names[f[8]] else {
            expect(false, "N2 shared layout cases: malformed row \(line)")
            continue
        }
        rows += 1
        let shape = ints(f[1]), strides = ints(f[2]), write = f[5] == "write"
        // The storage size, computed here with its own overflow checks (not by Layout).
        var extent = 0
        var overflow = false
        if shape.allSatisfy({ $0 > 0 }) && shape.count == strides.count {
            var e = offset.addingReportingOverflow(width)
            overflow = overflow || e.overflow
            for (n, st) in zip(shape, strides) where n > 1 {
                let b = st.multipliedReportingOverflow(by: width)
                let span = (n - 1).multipliedReportingOverflow(by: b.partialValue)
                e = e.partialValue.addingReportingOverflow(span.partialValue)
                overflow = overflow || b.overflow || span.overflow || e.overflow
            }
            extent = e.partialValue
        }
        let storage: Int = switch f[6] {
        case "extent": overflow ? 64 : extent
        case "short": overflow ? 64 : extent - 1
        default: Int(f[6])!
        }
        let status = code {
            let p = try Layout.plan(shape: shape, elementStrides: strides, elementSize: width, forWriting: write,
                                    byteOffset: offset)
            try Layout.requireFits(p, storageBytes: storage, "case")
        }
        expect(status == expected, "N2 shared layout case \(f[0]) (\(f[5])): native \(f[8]), got status \(status)")
    }
    expect(rows >= 30, "N2 shared layout cases: \(rows) rows read")
}
// Bounded reproductions of the two load failure surfaces. Both leave the next load usable.
expect(code { let _: Int = try FunctionLoading.load("main") { nil } } == Status.loadFailed,
       "declared function returning nil gives typed load failure")
expect(code { let _: Int = try FunctionLoading.load("main") { throw CocoaError(.fileReadCorruptFile) } }
       == Status.loadFailed, "simulated cache mismatch gives typed load failure")
final class LoadProbe: @unchecked Sendable {
    let lock = NSLock()
    var active = 0
    var peak = 0
    var completed = 0
    func enter() -> Int {
        lock.withLock { active += 1; peak = max(peak, active) }
        Thread.sleep(forTimeInterval: 0.001)
        lock.withLock { active -= 1; completed += 1 }
        return 1
    }
}
let loadProbe = LoadProbe()
DispatchQueue.concurrentPerform(iterations: 4) { _ in
    _ = try? FunctionLoading.load("main") { loadProbe.enter() }
}
expect(loadProbe.peak == 1 && loadProbe.completed == 4 && loadProbe.active == 0,
       "bounded concurrent function loads serialize and recover")

sharedLayoutCases(CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : nil)

print("# bridge_selftest: \(passed) passed, \(failures) failed")
exit(failures == 0 ? 0 : 1)
