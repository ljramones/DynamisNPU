// Status codes, feature bits, thread-local error state and the wrapper every
// exported call runs in. No Core AI dependency: this file is also compiled
// into the pure-Swift self-test.

import Foundation

let abiVersion: UInt32 = 2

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
    static let abiMismatch: Int32 = 12
    static let policyRefused: Int32 = 13
}

enum Feature {
    static let statusOnEveryCall: UInt64 = 1 << 0
    static let generationHandles: UInt64 = 1 << 1
    static let callLeases: UInt64 = 1 << 2
    static let policyRefusal: UInt64 = 1 << 3
    static let checkedLayout: UInt64 = 1 << 4
    static let libraryIdentity: UInt64 = 1 << 5
    static let testHooks: UInt64 = 1 << 63

    static let named: [(UInt64, String)] = [
        (statusOnEveryCall, "status-on-every-call"),
        (generationHandles, "generation-handles"),
        (callLeases, "call-leases"),
        (policyRefusal, "policy-refusal"),
        (checkedLayout, "checked-layout"),
        (libraryIdentity, "library-identity"),
        (testHooks, "test-hooks"),
    ]

    static var provided: UInt64 {
        var bits = statusOnEveryCall | generationHandles | callLeases | policyRefusal | checkedLayout | libraryIdentity
        #if DNPU_TEST_HOOKS
        bits |= testHooks
        #endif
        return bits
    }

    static func names(_ bits: UInt64) -> [String] {
        named.filter { bits & $0.0 != 0 }.map { $0.1 }
    }
}

struct BridgeError: Error {
    let code: Int32
    let message: String
    init(_ code: Int32, _ message: String) {
        self.code = code
        self.message = message
    }
}

// MARK: - Thread-local error and status

private let errorKey: pthread_key_t = {
    var key = pthread_key_t()
    pthread_key_create(&key) { free($0) }
    return key
}()

/// Status + 1, stored as a pointer bit pattern, so that "never set" reads as OK.
private let statusKey: pthread_key_t = {
    var key = pthread_key_t()
    pthread_key_create(&key, nil)
    return key
}()

nonisolated(unsafe) private let emptyCString: UnsafePointer<CChar> = {
    let pointer = UnsafeMutablePointer<CChar>.allocate(capacity: 1)
    pointer.initialize(to: 0)
    return UnsafePointer(pointer)
}()

private func setError(_ message: String?) {
    if let old = pthread_getspecific(errorKey) {
        free(old)
    }
    pthread_setspecific(errorKey, message.flatMap { strdup($0) })
}

private func setStatus(_ status: Int32) {
    pthread_setspecific(statusKey, UnsafeRawPointer(bitPattern: Int(status) + 1))
}

func lastErrorMessage() -> UnsafePointer<CChar> {
    guard let current = pthread_getspecific(errorKey) else { return emptyCString }
    return UnsafePointer(current.assumingMemoryBound(to: CChar.self))
}

func lastStatus() -> Int32 {
    guard let raw = pthread_getspecific(statusKey) else { return Status.ok }
    return Int32(truncatingIfNeeded: Int(bitPattern: raw) - 1)
}

/// Runs one exported call: clears the thread's error, converts every thrown
/// error into a status code and records the outcome. Swift errors never cross
/// the C boundary.
func guarded(_ body: () throws -> Int32) -> Int32 {
    setError(nil)
    let status: Int32
    do {
        status = try body()
    } catch let error as BridgeError {
        setError(error.message)
        status = error.code
    } catch {
        setError(String(describing: error))
        status = Status.executionFailed
    }
    setStatus(status)
    return status
}

// MARK: - Argument checks

func string(_ pointer: UnsafePointer<CChar>?, _ what: String) throws -> String {
    guard let pointer else { throw BridgeError(Status.invalidArgument, "null \(what)") }
    return String(cString: pointer)
}

/// An incoming function or binding name, decoded exactly (N2 corrections, finding A): ill-formed
/// UTF-8 is INVALID_ARGUMENT instead of being repaired with U+FFFD, so a name is never matched to
/// a declared name it does not equal byte for byte. A C string cannot carry U+0000, so every name
/// that arrives here has none; the Java layer refuses such names before they are converted.
func decodedName(_ pointer: UnsafePointer<CChar>?, _ what: String) throws -> String {
    guard let pointer else { throw BridgeError(Status.invalidArgument, "null \(what)") }
    guard let decoded = String(validatingCString: pointer) else {
        throw BridgeError(Status.invalidArgument, "\(what) is not well-formed UTF-8")
    }
    return decoded
}

/// A declared function or binding name as the C ABI will return it: refused with UNSUPPORTED if it
/// contains U+0000, which a C string would end at, so a caller could never name it exactly.
func exportable(_ value: String) throws -> String {
    if value.utf8.contains(0) {
        throw BridgeError(Status.unsupported, "a declared name contains U+0000, which the C ABI cannot carry")
    }
    return value
}

/// A non-null, naturally aligned pointer, or INVALID_ARGUMENT before any access.
func aligned<T>(_ pointer: UnsafeMutablePointer<T>?, _ what: String) throws -> UnsafeMutablePointer<T> {
    guard let pointer else { throw BridgeError(Status.invalidArgument, "null \(what)") }
    guard Int(bitPattern: pointer) % MemoryLayout<T>.alignment == 0 else {
        throw BridgeError(Status.invalidArgument, "\(what) is not \(MemoryLayout<T>.alignment)-byte aligned")
    }
    return pointer
}

func aligned<T>(_ pointer: UnsafePointer<T>?, _ what: String) throws -> UnsafePointer<T> {
    guard let pointer else { throw BridgeError(Status.invalidArgument, "null \(what)") }
    guard Int(bitPattern: pointer) % MemoryLayout<T>.alignment == 0 else {
        throw BridgeError(Status.invalidArgument, "\(what) is not \(MemoryLayout<T>.alignment)-byte aligned")
    }
    return pointer
}

/// Optional pointer: nil stays nil; a non-nil pointer must be aligned.
func alignedIfPresent<T>(_ pointer: UnsafeMutablePointer<T>?, _ what: String) throws -> UnsafeMutablePointer<T>? {
    guard let pointer else { return nil }
    return try aligned(pointer, what)
}

func writeJSON(_ object: Any, _ buffer: UnsafeMutablePointer<CChar>?, _ capacity: UInt64,
               _ length: UnsafeMutablePointer<UInt64>?) throws -> Int32 {
    let length = try aligned(length, "length pointer")
    // JSONSerialization raises an Objective-C exception, which Swift cannot
    // catch, for an invalid object. Check first so nothing escapes.
    guard JSONSerialization.isValidJSONObject(object) else {
        throw BridgeError(Status.executionFailed, "internal: report is not a valid JSON object")
    }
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

// MARK: - Scalar types

func scalarName(_ code: Int32) -> String {
    let names = ["other", "float32", "float16", "bfloat16", "int32", "int64", "int16", "int8", "uint8", "uint16", "uint32", "bool"]
    return names.indices.contains(Int(code)) ? names[Int(code)] : "code \(code)"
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

/// Core AI can return nil for a known function or fail while resolving cached state.
/// Serialize only function loading. Inference on independent sessions stays independent.
enum FunctionLoading {
    private static let lock = NSLock()

    static func load<T>(_ name: String, from provider: () throws -> T?) throws -> T {
        try lock.withLock {
            do {
                guard let value = try provider() else {
                    throw BridgeError(Status.loadFailed, "provider returned nil loading declared function '\(name)'")
                }
                return value
            } catch {
                throw BridgeError(Status.loadFailed, "could not load declared function '\(name)': \(error)")
            }
        }
    }
}
