// The Core AI backend. Load, specialization and run are unchanged from ABI 1
// (cache first, then AIModel.specialize; InferenceFunction.run(inputs:));
// only their placement behind ModelBackend and FunctionBackend is new.
//
// This is the only part of the bridge that cannot be exercised offline: it
// needs an actual .aimodel load and is covered by the model-call checks.

import CoreAI
import Foundation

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

/// Core AI options for an accepted policy. Refused policies never get here.
func specializationOptions(_ decision: PolicyDecision) throws -> SpecializationOptions {
    if decision.isCPUOnly { return .cpuOnly }
    guard let preference = decision.preference else { return .default }
    let kind: ComputeUnitKind = switch preference {
    case .cpu: .cpu
    case .gpu: .gpu
    case .neuralEngine: .neuralEngine
    }
    guard ComputeUnitKind.availableKinds.contains(kind) else {
        throw BridgeError(Status.unavailable, "compute unit \(kindName(kind)) is not available on this device")
    }
    return SpecializationOptions(preferredComputeUnitKind: kind)
}

func valueSpec(_ nd: NDArrayDescriptor) -> ValueSpec {
    ValueSpec(scalarCode: scalarCode(nd.scalarType), shape: nd.shape, interleaved: nd.interleaveLayout != nil,
              allocate: { given in NDArray(descriptor: nd.hasDynamicShape ? nd.resolvingDynamicDimensions(given) : nd) })
}

func valueNames(_ descriptor: InferenceFunctionDescriptor, _ kind: Int32) throws -> [String] {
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
    case .image: throw BridgeError(Status.unsupported, "'\(name)' is an image value; ABI 2 transfers NDArrays only")
    @unknown default: throw BridgeError(Status.unsupported, "'\(name)' has an unknown value kind")
    }
}

final class CoreAIModelBackend: ModelBackend, @unchecked Sendable {
    let model: AIModel
    let options: SpecializationOptions
    let source: String
    let functionNames: [String]

    private init(model: AIModel, options: SpecializationOptions, source: String) {
        self.model = model
        self.options = options
        self.source = source
        self.functionNames = model.functionNames.sorted()
    }

    static func load(path: String, decision: PolicyDecision) throws -> CoreAIModelBackend {
        let options = try specializationOptions(decision)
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
        return CoreAIModelBackend(model: loaded.0, options: options, source: loaded.1)
    }

    func descriptor(_ function: String) throws -> InferenceFunctionDescriptor {
        guard let descriptor = model.functionDescriptor(for: function) else {
            throw BridgeError(Status.notFound, "function '\(function)' not found; have \(functionNames)")
        }
        return descriptor
    }

    func valueNames(_ function: String, _ kind: Int32) throws -> [String] {
        try DynamisNPUBridge.valueNames(descriptor(function), kind)
    }

    func valueSpec(_ function: String, _ kind: Int32, _ name: String) throws -> ValueSpec {
        DynamisNPUBridge.valueSpec(try ndDescriptor(descriptor(function), kind, name))
    }

    func reportFields() -> [String: Any] {
        [
            "backend": "core-ai",
            // What Core AI is permitted to use under these options. A preference
            // is not a restriction, and neither is evidence of placement.
            "permitted_kinds": options.allowedComputeUnitKinds.map(kindName).sorted(),
            "preferred_kind": options.preferredComputeUnitKind.map(kindName) ?? NSNull(),
            "expect_frequent_reshapes": options.expectFrequentReshapes,
            "specialization_source": source,
        ]
    }

    func openFunction(_ name: String) throws -> any FunctionBackend {
        guard functionNames.contains(name) else {
            throw BridgeError(Status.notFound, "function '\(name)' not found; have \(functionNames)")
        }
        let loaded: InferenceFunction?
        do {
            loaded = try model.loadFunction(named: name)
        } catch {
            throw BridgeError(Status.loadFailed, "Core AI could not load function '\(name)': \(error)")
        }
        guard let loaded else { throw BridgeError(Status.notFound, "function '\(name)' not found") }
        return CoreAIFunction(function: loaded)
    }
}

final class CoreAIFunction: FunctionBackend, @unchecked Sendable {
    let function: InferenceFunction
    let descriptor: InferenceFunctionDescriptor
    let inputNames: [String]
    let outputNames: [String]

    init(function: InferenceFunction) {
        self.function = function
        self.descriptor = function.descriptor
        self.inputNames = descriptor.inputNames
        self.outputNames = descriptor.outputNames
    }

    func inputSpec(_ name: String) throws -> ValueSpec {
        valueSpec(try ndDescriptor(descriptor, ValueKind.input, name))
    }

    func run(_ inputs: [String: NDArray]) async throws -> [String: NDArray] {
        var results = try await function.run(inputs: inputs)
        var produced: [String: NDArray] = [:]
        for name in outputNames {
            guard let value = results.remove(name) else {
                throw BridgeError(Status.executionFailed, "run produced no output '\(name)'")
            }
            guard let array = value.ndArray else {
                throw BridgeError(Status.executionFailed, "output '\(name)' is not an NDArray")
            }
            produced[name] = array
        }
        return produced
    }
}

// MARK: - Blocking helper (finding F6: documented, optimization deferred to N5b)

final class ResultBox<T>: @unchecked Sendable {
    var value: Result<T, any Error>?
}

/// Runs async Core AI work to completion on the calling thread, which parks
/// on a semaphore meanwhile. Callers must not be Swift concurrency threads.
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
