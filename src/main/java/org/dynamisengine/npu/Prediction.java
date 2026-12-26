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

    public enum Profile { DEFAULT, DIAGNOSTIC }

    public enum EvidenceRequirement { NONE, ATTRIBUTABLE_NEURAL_ENGINE }

    /** Assesses the immutable, unobserved receipt. An observer decision is issued separately. */
    public String evidenceOutcome(EvidenceRequirement requirement) {
        return switch (requirement) {
            case NONE -> "not-required";
            case ATTRIBUTABLE_NEURAL_ENGINE -> "unmet";
        };
    }

    public String receiptSha256() { return hashText(receiptJson); }

    private static String hashText(String text) {
        return HexFormat.of().formatHex(ModelArtifact.digest().digest(text.getBytes(StandardCharsets.UTF_8)));
    }

    static final class Receipt {
        final Map<String, Object> fields = new LinkedHashMap<>();
        String stage = "validation";

        private final Profile profile;
        private final Map<String, Long> boundaries = new LinkedHashMap<>();

        void mark(String name) {
            stage = name;
            boundaries.put(name, System.nanoTime());
        }

        Receipt(NpuSession session, Profile profile, long entered) {
            this.profile = profile;
            boundaries.put("entry", entered);
            boundaries.put("validation", System.nanoTime());
            var model = session.model();
            if (model.artifactDigest == null) {
                throw new NpuException(NpuException.Code.INVALID_ARGUMENT, "prepare an inspected ModelArtifact first");
            }
            var bridge = NpuRuntime.libraryIdentity();
            fields.put("invocation_id", UUID.randomUUID().toString());
            fields.put("schema", "dynamisnpu.prediction/2");
            fields.put("profile", profile.name());
            fields.put("session_id", session.sessionId);
            var process = ProcessHandle.current();
            fields.put("pid", process.pid());
            fields.put("process_start", process.info().startInstant().map(Object::toString).orElse("unknown"));
            fields.put("provider", "core-ai");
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
            var policy = Map.of("requested", model.request.id(), "effective", model.policy().id(),
                    "cpu_alternative_authorized", model.policy() != model.request);
            fields.put("policy", policy);
            fields.put("policy_sha256", hashText(Json.write(List.of(model.request.id(), model.policy().id(),
                    model.policy() != model.request))));
            fields.put("preparation_key", hashText(Json.write(List.of(model.artifactDigest, session.signature().name(),
                    model.policy().id(), bridge.sha256(), bridge.abi(), runtime.get("os_version_string"),
                    runtime.get("device_architecture_name"), Build.jar))));
            fields.put("preparation_ns", model.preparationNs);
            fields.put("observer", Map.of("source","none","validity","absent","scope","none",
                    "observed_devices","unknown","matched_ids","none","alignment_uncertainty_ns","unknown"));
            fields.put("fallback", Map.of("permission", model.policy().permitsFallback() ? "permitted" : "excluded-by-policy",
                    "observed","unknown","scheduler_reason","unknown"));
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
            boundaries.put("receipt_snapshot", System.nanoTime());
            fields.put("timing", Map.of("clock","java.lang.System.nanoTime","units","ns","boundaries",boundaries,
                    "provider_queue","unknown","device_execution","unknown"));
            fields.put("movement", Map.of("internal","unknown","caller_conversion","none","accounting","B-1 lower bound"));
            fields.put("outcome", Map.of("valid_outputs",status == NpuException.Code.OK, "evidence","absent",
                    "native_quiescence",boundaries.containsKey("output") ? "await-completed" : "unknown",
                    "cleanup","session-lifecycle-pending","state","stateless-request",
                    "refusal_stage",status == NpuException.Code.OK ? "none" : stage,
                    "reason",status.name()));
            return new Prediction(outputs, status, Json.write(fields));
        }

        private static List<Map<String, Object>> descriptors(List<TensorSpec> specs) {
            return specs.stream().map(s -> Map.<String, Object>of("name", s.name(), "dtype", s.type().name(),
                    "shape", s.shape())).toList();
        }

        private Map<String, Object> tensors(Map<String, Tensor> values) {
            var descriptions = new LinkedHashMap<String, Object>();
            values.forEach((name,t) -> {
                var tensor = new LinkedHashMap<String, Object>();
                tensor.put("dtype", t.type().name());
                tensor.put("shape", t.shapeList());
                tensor.put("bytes", t.byteCount());
                if (profile == Profile.DIAGNOSTIC) {
                    tensor.put("sha256", HexFormat.of().formatHex(ModelArtifact.digest().digest(t.bytesUnsafe())));
                }
                descriptions.put(name,tensor);
            });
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
