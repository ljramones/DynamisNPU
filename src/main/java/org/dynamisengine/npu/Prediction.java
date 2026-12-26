package org.dynamisengine.npu;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import org.dynamisengine.npu.internal.Json;

/** Owned outputs and a payload-free receipt. Provider/request failures have empty outputs and a typed status. */
public record Prediction(Map<String, Tensor> outputs, NpuException.Code status, String receiptJson) {
    public Prediction {
        outputs = Map.copyOf(outputs);
    }

    static final class Receipt {
        final Map<String, Object> fields = new LinkedHashMap<>();
        String stage = "validation";

        Receipt(NpuSession session) {
            var model = session.model();
            if (model.artifactDigest == null) {
                throw new NpuException(NpuException.Code.INVALID_ARGUMENT, "prepare an inspected ModelArtifact first");
            }
            var bridge = NpuRuntime.libraryIdentity();
            fields.put("invocation_id", UUID.randomUUID().toString());
            fields.put("candidate", Build.commit);
            fields.put("jar_sha256", Build.jar);
            fields.put("bridge_sha256", bridge.sha256());
            fields.put("bridge_abi", bridge.abi());
            fields.put("java_runtime", Runtime.version().toString());
            var runtime = Json.parseObject(NpuRuntime.runtimeInfoJson());
            runtime.remove("library_path");
            fields.put("provider_runtime", runtime);
            fields.put("platform", System.getProperty("os.name") + " " + System.getProperty("os.arch"));
            fields.put("artifact_sha256", model.artifactDigest);
            fields.put("function", session.signature().name());
            fields.put("declared_inputs", descriptors(session.signature().inputs()));
            fields.put("declared_outputs", descriptors(session.signature().outputs()));
            fields.put("placement", Json.parse(model.placement().toJson()));
            fields.put("inputs", Map.of());
        }

        void inputs(Map<String, Tensor> inputs, FunctionSignature signature) {
            var known = new LinkedHashMap<String, Tensor>();
            for (TensorSpec spec : signature.inputs()) {
                Tensor value = inputs.get(spec.name());
                if (value != null) known.put(spec.name(), value);
            }
            fields.put("inputs", tensors(known));
        }

        Prediction finish(Map<String, Tensor> outputs, NpuException.Code status, Map<String, Long> before,
                          Map<String, Long> after) {
            var delta = new LinkedHashMap<String, Long>();
            after.forEach((k,v) -> delta.put(k, v - before.get(k)));
            fields.put("transfers_before", before);
            fields.put("transfers_delta", delta);
            fields.put("transfers_after", after);
            fields.put("stage", stage);
            fields.put("status", status.name());
            fields.put("outputs", tensors(outputs));
            return new Prediction(outputs, status, Json.write(fields));
        }

        private static List<Map<String, Object>> descriptors(List<TensorSpec> specs) {
            return specs.stream().map(s -> Map.<String, Object>of("name", s.name(), "dtype", s.type().name(),
                    "shape", s.shape())).toList();
        }

        private static Map<String, Object> tensors(Map<String, Tensor> values) {
            var descriptions = new LinkedHashMap<String, Object>();
            values.forEach((name,t) -> descriptions.put(name, Map.of("dtype", t.type().name(), "shape", t.shapeList(),
                    "bytes", t.byteCount(), "sha256", HexFormat.of().formatHex(ModelArtifact.digest().digest(t.bytesUnsafe())))));
            return descriptions;
        }
    }

    private static final class Build {
        static final String commit = commit();
        static final String jar = jar();

        static String commit() {
            try (var in = Prediction.class.getResourceAsStream("/native/macos-aarch64/build-revision.txt")) {
                return in == null ? "unknown" : new String(in.readAllBytes(), StandardCharsets.UTF_8).strip();
            } catch (IOException e) { return "unknown"; }
        }

        static String jar() {
            try {
                Path path = Path.of(Prediction.class.getProtectionDomain().getCodeSource().getLocation().toURI());
                return Files.isRegularFile(path) ? ModelArtifact.hash(path) : "exploded-classes";
            } catch (Exception e) { return "unknown"; }
        }
    }
}
