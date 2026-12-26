// Checked size arithmetic and strided layouts (findings F2 and F7).
//
// Rule: every size and offset is computed with overflow-checked arithmetic,
// and a layout is validated completely (stride count, sign, maximum offset
// within the storage, and for a layout that will be written, a proof that no
// two elements share storage) before any byte is written. A violation is a
// typed BridgeError; nothing here traps on caller input. Strides are in
// elements, as Core AI reports them.
//
// Writable layouts (review finding R5). Distinct elements must land on
// distinct offsets, or one input value would silently overwrite another. The
// proof is conservative: ignoring unit dimensions, sort the dimensions by
// stride; each stride must exceed the largest offset reachable with the
// smaller-stride dimensions, sum((extent - 1) * stride). Dense, padded,
// transposed and permuted layouts satisfy it. Layouts it cannot prove are
// refused as UNSUPPORTED even when their offsets happen to be distinct, for
// example shape [2,3] with strides [3,2] (offsets 0,2,4,3,5,7): an
// interleaving of dimensions that no Core AI dense or padded allocation
// produces. Read-only layouts may overlap: reading one stored value into
// several elements (a broadcast) is harmless, so only sign, span and fit
// are checked for them.
//
// No Core AI dependency: this file is also compiled into the self-test.

import Foundation

enum Checked {
    static func multiply(_ a: Int, _ b: Int, _ what: @autoclosure () -> String) throws -> Int {
        let (result, overflow) = a.multipliedReportingOverflow(by: b)
        guard !overflow else { throw BridgeError(Status.invalidArgument, "\(what()) overflows") }
        return result
    }

    static func add(_ a: Int, _ b: Int, _ what: @autoclosure () -> String) throws -> Int {
        let (result, overflow) = a.addingReportingOverflow(b)
        guard !overflow else { throw BridgeError(Status.invalidArgument, "\(what()) overflows") }
        return result
    }
}

struct LayoutPlan: Equatable {
    let shape: [Int]
    let strides: [Int]
    let elementSize: Int
    let elementCount: Int
    /// Bytes of the contiguous row-major form: elementCount * elementSize.
    let denseBytes: Int
    /// Bytes from the first to one past the last addressed element.
    let extentBytes: Int
    let rowMajor: Bool
}

enum Layout {
    /// Element count with checked arithmetic. Inputs need positive dimensions;
    /// outputs may report empty ones.
    static func elementCount(_ shape: [Int], allowZero: Bool = false) throws -> Int {
        var count = 1
        for (d, extent) in shape.enumerated() {
            guard extent > 0 || (allowZero && extent == 0) else {
                throw BridgeError(Status.shapeMismatch, "dimension \(d) is \(extent); dimensions must be positive")
            }
            count = try Checked.multiply(count, extent, "element count of shape \(shape)")
        }
        return count
    }

    static func isRowMajor(shape: [Int], strides: [Int]) -> Bool {
        guard shape.count == strides.count else { return false }
        var expected = 1
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[d] != 1 && strides[d] != expected { return false }
            let (next, overflow) = expected.multipliedReportingOverflow(by: shape[d])
            if overflow { return false }
            expected = next
        }
        return true
    }

    /// Validates a strided layout and computes its sizes. `forWriting` also
    /// requires a proof that distinct elements occupy distinct offsets (see
    /// the file comment); zero strides on non-unit dimensions are the
    /// simplest case it refuses.
    static func plan(shape: [Int], strides: [Int], elementSize: Int, forWriting: Bool) throws -> LayoutPlan {
        guard elementSize > 0 else { throw BridgeError(Status.unsupported, "element size \(elementSize)") }
        guard strides.count == shape.count else {
            throw BridgeError(Status.unsupported, "layout has \(strides.count) strides for rank \(shape.count)")
        }
        let count = try elementCount(shape, allowZero: !forWriting)
        let dense = try Checked.multiply(count, elementSize, "byte count of shape \(shape)")
        var maxOffset = 0
        for d in 0..<shape.count {
            guard strides[d] >= 0 else {
                throw BridgeError(Status.unsupported, "negative stride \(strides[d]) in dimension \(d)")
            }
            if forWriting && strides[d] == 0 && shape[d] > 1 {
                throw BridgeError(Status.unsupported, "zero stride in dimension \(d) of extent \(shape[d]) aliases input elements")
            }
            guard shape[d] > 0 else { continue }
            let span = try Checked.multiply(shape[d] - 1, strides[d], "offset span of dimension \(d)")
            maxOffset = try Checked.add(maxOffset, span, "maximum element offset")
        }
        if forWriting {
            try requireNonOverlapping(shape: shape, strides: strides)
        }
        let extent = count == 0 ? 0 : try Checked.multiply(
            try Checked.add(maxOffset, 1, "maximum element offset"), elementSize, "layout extent in bytes")
        // A unit dimension's stride never moves the offset; zero it so the
        // walk below cannot overflow on an arbitrary stride value.
        let walk = (0..<shape.count).map { shape[$0] == 1 ? 0 : strides[$0] }
        return LayoutPlan(shape: shape, strides: walk, elementSize: elementSize, elementCount: count,
                          denseBytes: dense, extentBytes: extent, rowMajor: isRowMajor(shape: shape, strides: strides))
    }

    /// The conservative injectivity proof for a writable layout. Strides are
    /// already known non-negative and their spans already summed without
    /// overflow; the sums here are checked anyway.
    static func requireNonOverlapping(shape: [Int], strides: [Int]) throws {
        let moving = shape.indices.filter { shape[$0] > 1 }.sorted { (strides[$0], $0) < (strides[$1], $1) }
        var reach = 0
        for d in moving {
            guard strides[d] > reach else {
                throw BridgeError(Status.unsupported,
                                  "writable layout shape \(shape) strides \(strides): distinct elements could share storage "
                                  + "(dimension \(d) stride \(strides[d]) does not exceed offset \(reach) reachable by smaller strides)")
            }
            reach = try Checked.add(reach, try Checked.multiply(shape[d] - 1, strides[d], "offset span of dimension \(d)"),
                                    "reachable element offset")
        }
    }

    /// Fails unless the plan's extent fits the storage.
    static func requireFits(_ plan: LayoutPlan, storageBytes: Int, _ what: String) throws {
        guard plan.extentBytes <= storageBytes else {
            throw BridgeError(Status.unsupported,
                              "\(what) layout addresses \(plan.extentBytes) bytes but its storage holds \(storageBytes)")
        }
    }

    /// Visits each element in row-major order with its strided element offset.
    /// The plan must have been validated. Intermediate sums use wrapping
    /// arithmetic; every offset passed to body is exact and within the extent.
    static func forEachOffset(_ plan: LayoutPlan, _ body: (_ linear: Int, _ offset: Int) -> Void) {
        let rank = plan.shape.count
        guard plan.elementCount > 0 else { return }
        var index = [Int](repeating: 0, count: rank)
        var offset = 0
        for linear in 0..<plan.elementCount {
            body(linear, offset)
            var d = rank - 1
            while d >= 0 {
                index[d] += 1
                offset = offset &+ plan.strides[d]
                if index[d] < plan.shape[d] { break }
                offset = offset &- (plan.strides[d] &* plan.shape[d])
                index[d] = 0
                d -= 1
            }
        }
    }

    /// Copies dense row-major source bytes into strided storage. The storage
    /// size is checked against the plan first, and again for every element.
    static func copyIn(from source: UnsafeRawPointer, sourceBytes: Int, to storage: UnsafeMutableRawBufferPointer,
                       _ plan: LayoutPlan) throws {
        guard sourceBytes == plan.denseBytes else {
            throw BridgeError(Status.invalidArgument, "source has \(sourceBytes) bytes, layout needs \(plan.denseBytes)")
        }
        try requireFits(plan, storageBytes: storage.count, "input")
        guard let base = storage.baseAddress else {
            if plan.denseBytes == 0 { return }
            throw BridgeError(Status.executionFailed, "input storage has no address")
        }
        if plan.rowMajor {
            base.copyMemory(from: source, byteCount: plan.denseBytes)
            return
        }
        let size = plan.elementSize
        var outOfBounds = false
        forEachOffset(plan) { linear, offset in
            let byte = offset * size
            guard byte >= 0, byte + size <= storage.count else {
                outOfBounds = true
                return
            }
            (base + byte).copyMemory(from: source + linear * size, byteCount: size)
        }
        if outOfBounds { throw BridgeError(Status.executionFailed, "internal: strided input copy left its storage") }
    }

    /// Copies strided storage into dense row-major destination bytes.
    static func copyOut(from storage: UnsafeRawBufferPointer, to destination: UnsafeMutableRawPointer,
                        capacity: Int, _ plan: LayoutPlan) throws {
        guard capacity >= plan.denseBytes else {
            throw BridgeError(Status.bufferTooSmall, "output needs \(plan.denseBytes) bytes, capacity is \(capacity)")
        }
        try requireFits(plan, storageBytes: storage.count, "output")
        guard let base = storage.baseAddress else {
            if plan.denseBytes == 0 { return }
            throw BridgeError(Status.executionFailed, "output storage has no address")
        }
        if plan.rowMajor {
            destination.copyMemory(from: base, byteCount: plan.denseBytes)
            return
        }
        let size = plan.elementSize
        var outOfBounds = false
        forEachOffset(plan) { linear, offset in
            let byte = offset * size
            guard byte >= 0, byte + size <= storage.count else {
                outOfBounds = true
                return
            }
            (destination + linear * size).copyMemory(from: base + byte, byteCount: size)
        }
        if outOfBounds { throw BridgeError(Status.executionFailed, "internal: strided output copy left its storage") }
    }
}
