// Generation-tagged handle table with call leases (findings F1 and F4).
//
// A handle is an opaque token: (generation << 32) | (slot index + 1). It is
// never an address, so a released handle cannot resolve to a newer object
// that happens to reuse memory. Every state change happens under one lock:
//
//   register  validates the parent (if any), takes a slot, and increments the
//             parent's child count, atomically.
//   acquire   validates the handle and increments its lease count. A lease is
//             held for the whole of one exported call, including blocking
//             waits, and is returned by relinquish.
//   remove    validates the handle, refuses with BUSY while a lease or a child
//             exists or the caller's check fails, then clears the slot, bumps
//             its generation and decrements the parent's child count. It is
//             the only place a child count falls, and a handle can be removed
//             at most once, so a count falls exactly once per child.
//
// The table holds the strong reference to each object. Removed objects are
// returned to the caller and dropped after the lock is released.
//
// Lock order: the table lock may be held while taking an object's own lock
// (the remove check does this); no code takes the table lock while holding an
// object lock. Nothing blocks while holding the table lock.
//
// No Core AI dependency: this file is also compiled into the self-test.

import Foundation

enum HandleKind: UInt8, Sendable {
    case model = 1
    case session = 2

    var name: String { self == .model ? "model" : "session" }
}

struct Lease: Sendable {
    let index: Int
    let generation: UInt32
}

final class HandleTable: @unchecked Sendable {
    private struct Slot {
        var generation: UInt32 = 1
        var kind: HandleKind?
        var object: AnyObject?
        var leases = 0
        var parent: Int?
        var children = 0
    }

    static let maxSlots = 1 << 20

    private let lock = NSLock()
    private var slots: [Slot] = []
    private var freeList: [Int] = []

    static func encode(index: Int, generation: UInt32) -> UInt {
        (UInt(generation) << 32) | UInt(index + 1)
    }

    static func decode(_ raw: UInt) -> (index: Int, generation: UInt32)? {
        let low = raw & 0xFFFF_FFFF
        guard low != 0 else { return nil }
        return (Int(low) - 1, UInt32(truncatingIfNeeded: raw >> 32))
    }

    /// Caller holds the lock.
    private func locate(_ raw: UInt, _ kind: HandleKind) throws -> Int {
        guard raw != 0 else { throw BridgeError(Status.invalidArgument, "null \(kind.name) handle") }
        guard let (index, generation) = Self.decode(raw), index < slots.count,
              slots[index].generation == generation, let actual = slots[index].kind
        else {
            throw BridgeError(Status.state, "unknown or released \(kind.name) handle")
        }
        guard actual == kind else {
            throw BridgeError(Status.invalidArgument, "handle is a \(actual.name) handle, not a \(kind.name) handle")
        }
        return index
    }

    /// Registers an object. A session names its model as parent; the model's
    /// child count rises in the same critical section, so it never disagrees
    /// with the set of live sessions.
    func register(_ kind: HandleKind, _ object: AnyObject, parent: UInt? = nil) throws -> UInt {
        try lock.withLock {
            let parentIndex = try parent.map { try locate($0, .model) }
            let index: Int
            if let reused = freeList.popLast() {
                index = reused
            } else {
                guard slots.count < Self.maxSlots else {
                    throw BridgeError(Status.unavailable, "handle table is full (\(Self.maxSlots) live handles)")
                }
                slots.append(Slot())
                index = slots.count - 1
            }
            slots[index].kind = kind
            slots[index].object = object
            slots[index].leases = 0
            slots[index].parent = parentIndex
            slots[index].children = 0
            if let parentIndex {
                slots[parentIndex].children += 1
            }
            return Self.encode(index: index, generation: slots[index].generation)
        }
    }

    func acquire<T: AnyObject>(_ raw: UInt, _ kind: HandleKind, as type: T.Type) throws -> (T, Lease) {
        try lock.withLock {
            let index = try locate(raw, kind)
            guard let typed = slots[index].object as? T else {
                throw BridgeError(Status.invalidArgument, "\(kind.name) handle does not hold a \(T.self)")
            }
            slots[index].leases += 1
            return (typed, Lease(index: index, generation: slots[index].generation))
        }
    }

    func relinquish(_ lease: Lease) {
        lock.withLock {
            // A leased slot cannot be removed, so the generation still matches.
            if slots.indices.contains(lease.index), slots[lease.index].generation == lease.generation,
               slots[lease.index].leases > 0 {
                slots[lease.index].leases -= 1
            }
        }
    }

    /// Runs body with a lease held on the handle for its whole duration.
    func withLease<T: AnyObject, R>(_ raw: UInt, _ kind: HandleKind, as type: T.Type,
                                    _ body: (T) throws -> R) throws -> R {
        let (object, lease) = try acquire(raw, kind, as: type)
        defer { relinquish(lease) }
        return try body(object)
    }

    /// Removes a handle: the only successful path decrements the parent's
    /// child count. Returns the object so the caller drops it outside the lock.
    func remove(_ raw: UInt, _ kind: HandleKind, check: (AnyObject) throws -> Void) throws -> AnyObject {
        try lock.withLock {
            let index = try locate(raw, kind)
            guard slots[index].leases == 0 else {
                throw BridgeError(Status.busy, "\(kind.name) has \(slots[index].leases) call(s) in progress")
            }
            guard slots[index].children == 0 else {
                throw BridgeError(Status.busy, "model has \(slots[index].children) open session(s)")
            }
            guard let object = slots[index].object else {
                throw BridgeError(Status.state, "unknown or released \(kind.name) handle")
            }
            try check(object)
            if let parent = slots[index].parent, slots[parent].children > 0 {
                slots[parent].children -= 1
            }
            slots[index].object = nil
            slots[index].kind = nil
            slots[index].parent = nil
            slots[index].leases = 0
            slots[index].children = 0
            slots[index].generation = slots[index].generation &+ 1
            if slots[index].generation == 0 {
                slots[index].generation = 1
            }
            freeList.append(index)
            return object
        }
    }

    // MARK: Diagnostics (tests and reports)

    /// Live handles and the leases they hold.
    func census() -> (live: Int, leases: Int) {
        lock.withLock {
            slots.reduce((0, 0)) { acc, slot in
                slot.kind == nil ? acc : (acc.0 + 1, acc.1 + slot.leases)
            }
        }
    }

    func childCount(_ raw: UInt) throws -> Int {
        try lock.withLock { slots[try locate(raw, .model)].children }
    }

    func leaseCount(_ raw: UInt, _ kind: HandleKind) throws -> Int {
        try lock.withLock { slots[try locate(raw, kind)].leases }
    }
}

extension UInt {
    init(handle: UnsafeMutableRawPointer?) {
        self = handle.map { UInt(bitPattern: $0) } ?? 0
    }
}

extension UnsafeMutableRawPointer {
    /// Handles are never zero, so the conversion always succeeds.
    static func handle(_ raw: UInt) -> UnsafeMutableRawPointer? {
        UnsafeMutableRawPointer(bitPattern: raw)
    }
}
