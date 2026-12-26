// npu-native-check: the native Swift comparator for DynamisNPU N0.
//
// It calls Core AI directly and shares no code with the bridge, so its
// outputs are an independent reference for the Java route.
//
//   npu-native-check inventory [asset.aimodel ...]
//       Print runtime facts and, for each asset, its AIModelAsset summary.
//       Does not specialize or run anything.
//   npu-native-check run <fixture-dir> <default|cpu-only|prefer-cpu|prefer-gpu|prefer-neural-engine> <out-dir>
//       Load the fixture's asset, run its function once on the fixture's
//       inputs and write each output as contiguous row-major bytes plus
//       native-report.json.

import CoreAI
import Foundation

@main
struct NativeCheck {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        do {
            switch args.first {
            case "inventory":
                try inventory(assets: Array(args.dropFirst()))
            case "run", "run-aligned":
                guard args.count == 4 else { fail("expected fixture, policy and output directory") }
                try await run(fixture: URL(filePath: args[1]), policy: args[2], out: URL(filePath: args[3]), aligned: args[0] == "run-aligned")
            default:
                fail("usage: npu-native-check inventory [asset ...] | run <fixture-dir> <policy> <out-dir>")
            }
        } catch {
            fail("error: \(error)")
        }
    }

    static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(2)
    }

    // MARK: inventory

    static func kindName(_ kind: ComputeUnitKind) -> String {
        switch kind {
        case .cpu: "cpu"
        case .gpu: "gpu"
        case .neuralEngine: "neuralEngine"
        @unknown default: "unknown"
        }
    }

    static func runtimeFacts() -> [String: Any] {
        let os = ProcessInfo.processInfo.operatingSystemVersion
        return [
            "os_version": "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)",
            "os_version_string": ProcessInfo.processInfo.operatingSystemVersionString,
            "device_architecture_name": AIModel.deviceArchitectureName,
            "available_compute_unit_kinds": ComputeUnitKind.availableKinds.map(kindName).sorted(),
            "cpu_only_allowed_kinds": SpecializationOptions.cpuOnly.allowedComputeUnitKinds.map(kindName).sorted(),
            "default_allowed_kinds": SpecializationOptions.default.allowedComputeUnitKinds.map(kindName).sorted(),
            "default_preferred_kind": SpecializationOptions.default.preferredComputeUnitKind.map(kindName) as Any,
        ]
    }

    static func inventory(assets: [String]) throws {
        var report: [String: Any] = ["runtime": runtimeFacts()]
        var entries: [[String: Any]] = []
        for path in assets {
            let url = URL(filePath: path)
            var entry: [String: Any] = ["path_basename": url.lastPathComponent, "is_valid": AIModelAsset.isValid(at: url)]
            do {
                let asset = try AIModelAsset(contentsOf: url)
                let meta = asset.metadata
                entry["metadata"] = [
                    "author": meta.author, "license": meta.license, "description": meta.description,
                    "creation_date": meta.creationDate.map { ISO8601DateFormatter().string(from: $0) } as Any,
                    "creator_defined_keys": meta.creatorDefinedMetadata.keys.sorted(),
                ]
                if let summary = try asset.summary(includingStatistics: true) {
                    entry["functions"] = summary.functions.map { f in
                        [
                            "name": f.name,
                            "inputs": f.inputs.map { String(describing: $0) },
                            "states": f.states.map { String(describing: $0) },
                            "outputs": f.outputs.map { String(describing: $0) },
                        ] as [String: Any]
                    }
                    entry["compute_types"] = summary.computeTypes
                    entry["storage_types"] = summary.storageTypes.map { String(describing: $0) }
                    entry["operation_distribution"] = summary.operationDistribution.map { String(describing: $0) }
                } else {
                    entry["summary"] = NSNull()
                }
            } catch {
                entry["error"] = String(describing: error)
            }
            entries.append(entry)
        }
        report["assets"] = entries
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }

    // MARK: run

    static func options(_ policy: String) -> SpecializationOptions {
        switch policy {
        case "default": .default
        case "cpu-only": .cpuOnly
        case "prefer-cpu": SpecializationOptions(preferredComputeUnitKind: .cpu)
        case "prefer-gpu": SpecializationOptions(preferredComputeUnitKind: .gpu)
        case "prefer-neural-engine": SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        default: fail("unknown policy \(policy)")
        }
    }

    static func scalarType(_ name: String) -> NDArray.ScalarType {
        switch name {
        case "float32": .float32
        case "int32": .int32
        default: fail("fixture dtype \(name) not supported by the comparator")
        }
    }

    static func elementSize(_ type: NDArray.ScalarType) -> Int {
        switch type {
        case .float32, .int32, .uint32: 4
        case .float16, .bfloat16, .int16, .uint16: 2
        case .int8, .uint8, .bool: 1
        case .int64, .uint64, .float64: 8
        default: fail("element size unknown for \(type)")
        }
    }

    /// Copy a contiguous row-major buffer into an NDArray, honouring the array's strides.
    static func fill(_ array: inout NDArray, from bytes: Data) -> [Int] {
        let size = elementSize(array.scalarType)
        var observedStrides: [Int] = []
        array.mutableRawView().withUnsafeMutableBytes { base, shape, strides in
            let dims = (0..<shape.count).map { shape[$0] }
            let st = (0..<strides.count).map { strides[$0] }
            guard st.last == 1 || dims.last == 1 else { fail("unexpected strides \(st) for shape \(dims): expected element units") }
            observedStrides = st
            bytes.withUnsafeBytes { src in
                forEachIndex(dims) { linear, index in
                    var offset = 0
                    for d in 0..<index.count { offset += index[d] * st[d] }
                    (base + offset * size).copyMemory(from: src.baseAddress! + linear * size, byteCount: size)
                }
            }
        }
        return observedStrides
    }

    /// Copy an NDArray into a contiguous row-major buffer, honouring its strides.
    static func drain(_ array: NDArray) -> (Data, [Int], [Int]) {
        let size = elementSize(array.scalarType)
        var out = Data()
        var dimsOut: [Int] = []
        var stridesOut: [Int] = []
        array.rawView().withUnsafeBytes { base, shape, strides in
            let dims = (0..<shape.count).map { shape[$0] }
            let st = (0..<strides.count).map { strides[$0] }
            guard st.last == 1 || dims.last == 1 else { fail("unexpected strides \(st) for shape \(dims): expected element units") }
            dimsOut = dims
            stridesOut = st
            out = Data(count: dims.reduce(1, *) * size)
            out.withUnsafeMutableBytes { dst in
                forEachIndex(dims) { linear, index in
                    var offset = 0
                    for d in 0..<index.count { offset += index[d] * st[d] }
                    (dst.baseAddress! + linear * size).copyMemory(from: base + offset * size, byteCount: size)
                }
            }
        }
        return (out, dimsOut, stridesOut)
    }

    static func forEachIndex(_ dims: [Int], _ body: (Int, [Int]) -> Void) {
        let count = dims.reduce(1, *)
        var index = [Int](repeating: 0, count: dims.count)
        for linear in 0..<count {
            body(linear, index)
            var d = dims.count - 1
            while d >= 0 {
                index[d] += 1
                if index[d] < dims[d] { break }
                index[d] = 0
                d -= 1
            }
        }
    }

    static func run(fixture: URL, policy: String, out: URL, aligned: Bool) async throws {
        let manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fixture.appending(path: "fixture.json"))) as! [String: Any]
        let asset = fixture.appending(path: manifest["asset"] as! String)
        let functionName = manifest["function"] as! String
        let specialization = options(policy)

        let model: AIModel
        let source: String
        if aligned {
            if let cached = try AIModelCache.default.model(for: asset, options: specialization) {
                model = cached
                source = "cache"
            } else {
                model = try await AIModel.specialize(contentsOf: asset, options: specialization)
                source = "specialized"
            }
        } else {
            model = try await AIModel(contentsOf: asset, options: specialization)
            source = "unknown"
        }
        guard let function = try model.loadFunction(named: functionName) else {
            fail("function \(functionName) not found; have \(model.functionNames)")
        }

        var inputs: [String: NDArray] = [:]
        var inputReport: [[String: Any]] = []
        for spec in manifest["inputs"] as! [[String: Any]] {
            let name = spec["name"] as! String
            let shape = spec["shape"] as! [Int]
            var array = NDArray(shape: shape, scalarType: scalarType(spec["dtype"] as! String))
            let bytes = try Data(contentsOf: fixture.appending(path: spec["file"] as! String))
            guard bytes.count == shape.reduce(1, *) * elementSize(array.scalarType) else { fail("wrong input size") }
            let strides = fill(&array, from: bytes)
            guard drain(array).0 == bytes else { fail("input storage readback differs") }
            inputs[name] = array
            inputReport.append(["name": name, "shape": shape, "strides_elements": strides, "bytes_in": bytes.count, "dtype": spec["dtype"]!, "readback_equal": true])
        }

        var outputs = try await function.run(inputs: inputs)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var outputReport: [[String: Any]] = []
        for spec in manifest["outputs"] as! [[String: Any]] {
            let name = spec["name"] as! String
            guard let value = outputs.remove(name), let array = value.ndArray else {
                fail("output \(name) missing or not an NDArray")
            }
            let (data, shape, strides) = drain(array)
            try data.write(to: out.appending(path: "\(name).bin"))
            outputReport.append([
                "name": name, "scalar_type": String(describing: array.scalarType), "shape": shape,
                "strides_elements": strides, "bytes_out": data.count,
            ])
        }

        let report: [String: Any] = [
            "fixture": manifest["fixture"] as Any,
            "function": functionName,
            "policy": policy,
            "specialization_source": source,
            "load_path": aligned ? "cache-then-specialize" : "automatic",
            "precision": "provider default",
            "requested_allowed_kinds": specialization.allowedComputeUnitKinds.map(kindName).sorted(),
            "requested_preferred_kind": specialization.preferredComputeUnitKind.map(kindName) as Any,
            "runtime": runtimeFacts(),
            "inputs": inputReport,
            "outputs": outputReport,
        ]
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: out.appending(path: "native-report.json"))
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
