// Checked size arithmetic and strided layouts (findings F2 and F7).
//
// Rule: every size and offset is computed with overflow-checked arithmetic,
// and a layout is validated completely (stride count, sign, maximum offset
// within the storage, and for a layout that will be written, a proof that no
// two elements share storage) before any byte is written. A violation is a
// typed BridgeError; nothing here traps on caller input.
//
// Stride units (N2.1). Core AI reports strides in elements. `plan` converts
// them to byte strides exactly once, with checked multiplication, and every
// later computation (extent, overlap proof, the copy walk) uses the byte
// strides. Parameters and fields say which unit they hold: `elementStrides`
// are platform values kept for reports, `byteStrides` are the contract's.
// A unit or empty dimension never moves the offset, so its stride is not
// converted (an arbitrary value there must not overflow) and walks as 0.
//
// Extent (N2.1). For a nonempty view the exclusive end of the addressed bytes
// is byteOffset + elementSize + sum over dimensions of (extent - 1) * byteStride,
// all checked. The dense payload size, elementCount * elementSize, is computed
// and checked independently. An empty view addresses nothing.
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
    /// The platform's strides, in elements, as given. Reports only; never walked.
    let elementStrides: [Int]
    /// The contract's strides, in bytes: the one conversion from `elementStrides`.
    /// Unit and empty dimensions hold 0.
    let byteStrides: [Int]
    /// Byte offset of element (0, ..., 0) in the storage. Core AI storage starts at 0.
    let byteOffset: Int
    let elementSize: Int
    let elementCount: Int
    /// Bytes of the contiguous row-major form: elementCount * elementSize.
    let denseBytes: Int
    /// Exclusive end of the addressed bytes: byteOffset + elementSize + sum((extent - 1) * byteStride),
    /// or 0 for an empty view.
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

    /// Whether the byte strides describe the contiguous row-major form (unit dimensions ignored).
    static func isRowMajor(shape: [Int], byteStrides: [Int], elementSize: Int, byteOffset: Int = 0) -> Bool {
        guard shape.count == byteStrides.count, byteOffset == 0 else { return false }
        var expected = elementSize
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[d] > 1 && byteStrides[d] != expected { return false }
            let (next, overflow) = expected.multipliedReportingOverflow(by: max(shape[d], 1))
            if overflow { return false }
            expected = next
        }
        return true
    }

    /// Validates a strided layout and computes its sizes. Strides arrive in elements, as Core AI
    /// reports them, and are converted to bytes here, once. `forWriting` also requires a proof
    /// that distinct elements occupy distinct bytes (see the file comment); zero strides on
    /// non-unit dimensions are the simplest case it refuses.
    static func plan(shape: [Int], elementStrides: [Int], elementSize: Int, forWriting: Bool,
                     byteOffset: Int = 0) throws -> LayoutPlan {
        guard elementSize > 0 else { throw BridgeError(Status.unsupported, "element size \(elementSize)") }
        guard elementStrides.count == shape.count else {
            throw BridgeError(Status.unsupported, "layout has \(elementStrides.count) strides for rank \(shape.count)")
        }
        guard byteOffset >= 0 else { throw BridgeError(Status.unsupported, "negative byte offset \(byteOffset)") }
        guard byteOffset % elementSize == 0 else {
            throw BridgeError(Status.unsupported, "byte offset \(byteOffset) is not a multiple of the element size \(elementSize)")
        }
        let count = try elementCount(shape, allowZero: !forWriting)
        let dense = try Checked.multiply(count, elementSize, "byte count of shape \(shape)")
        var byteStrides = [Int](repeating: 0, count: shape.count)
        for d in 0..<shape.count {
            guard elementStrides[d] >= 0 else {
                throw BridgeError(Status.unsupported, "negative stride \(elementStrides[d]) in dimension \(d)")
            }
            if forWriting && elementStrides[d] == 0 && shape[d] > 1 {
                throw BridgeError(Status.unsupported,
                                  "zero stride in dimension \(d) of extent \(shape[d]) aliases input elements")
            }
            // The one conversion from platform element strides to contract byte strides.
            if shape[d] > 1 {
                byteStrides[d] = try Checked.multiply(elementStrides[d], elementSize, "byte stride of dimension \(d)")
            }
        }
        var extent = 0
        if count > 0 {
            extent = try Checked.add(byteOffset, elementSize, "layout extent in bytes")
            for d in 0..<shape.count where shape[d] > 1 {
                let span = try Checked.multiply(shape[d] - 1, byteStrides[d], "byte span of dimension \(d)")
                extent = try Checked.add(extent, span, "layout extent in bytes")
            }
        }
        if forWriting {
            try requireNonOverlapping(shape: shape, byteStrides: byteStrides, elementSize: elementSize)
        }
        return LayoutPlan(shape: shape, elementStrides: elementStrides, byteStrides: byteStrides, byteOffset: byteOffset,
                          elementSize: elementSize, elementCount: count, denseBytes: dense, extentBytes: extent,
                          rowMajor: isRowMajor(shape: shape, byteStrides: byteStrides, elementSize: elementSize,
                                               byteOffset: byteOffset))
    }

    /// The conservative injectivity proof for a writable layout, in bytes: taking the moving
    /// dimensions in increasing stride order, each byte stride must reach past the last byte of
    /// the largest element the smaller strides can address (stride >= reach + elementSize). The
    /// byte strides are multiples of the element size, so this is the element rule
    /// stride > reach expressed once in the contract's unit.
    static func requireNonOverlapping(shape: [Int], byteStrides: [Int], elementSize: Int) throws {
        let moving = shape.indices.filter { shape[$0] > 1 }.sorted { (byteStrides[$0], $0) < (byteStrides[$1], $1) }
        var reach = 0
        for d in moving {
            let needed = try Checked.add(reach, elementSize, "reachable byte offset")
            guard byteStrides[d] >= needed else {
                throw BridgeError(Status.unsupported,
                                  "writable layout shape \(shape) byte strides \(byteStrides): distinct elements could share storage "
                                  + "(dimension \(d) stride \(byteStrides[d]) bytes does not reach past byte \(reach) "
                                  + "addressed by smaller strides)")
            }
            reach = try Checked.add(reach, try Checked.multiply(shape[d] - 1, byteStrides[d], "byte span of dimension \(d)"),
                                    "reachable byte offset")
        }
    }

    /// Fails unless the plan's extent fits the storage.
    static func requireFits(_ plan: LayoutPlan, storageBytes: Int, _ what: String) throws {
        guard plan.extentBytes <= storageBytes else {
            throw BridgeError(Status.unsupported,
                              "\(what) layout addresses \(plan.extentBytes) bytes but its storage holds \(storageBytes)")
        }
    }

    /// Visits each element in row-major order with its byte offset in the storage. The plan
    /// must have been validated. Intermediate sums use wrapping arithmetic; every offset passed
    /// to body is exact, at least byteOffset, and ends within the extent.
    static func forEachByteOffset(_ plan: LayoutPlan, _ body: (_ linear: Int, _ byteOffset: Int) -> Void) {
        let rank = plan.shape.count
        guard plan.elementCount > 0 else { return }
        var index = [Int](repeating: 0, count: rank)
        var offset = plan.byteOffset
        for linear in 0..<plan.elementCount {
            body(linear, offset)
            var d = rank - 1
            while d >= 0 {
                index[d] += 1
                offset = offset &+ plan.byteStrides[d]
                if index[d] < plan.shape[d] { break }
                offset = offset &- (plan.byteStrides[d] &* plan.shape[d])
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
        forEachByteOffset(plan) { linear, byte in
            guard byte >= 0, byte <= storage.count - size else {
                outOfBounds = true
                return
            }
            (base + byte).copyMemory(from: source + linear &* size, byteCount: size)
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
        forEachByteOffset(plan) { linear, byte in
            guard byte >= 0, byte <= storage.count - size else {
                outOfBounds = true
                return
            }
            (destination + linear &* size).copyMemory(from: base + byte, byteCount: size)
        }
        if outOfBounds { throw BridgeError(Status.executionFailed, "internal: strided output copy left its storage") }
    }
}
