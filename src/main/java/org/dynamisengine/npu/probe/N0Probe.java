package org.dynamisengine.npu.probe;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import org.dynamisengine.npu.BridgeIdentity;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuRuntime;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.PlacementRecord;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;
import org.dynamisengine.npu.internal.Json;

/**
 * Runs one N0 arm on a fixture and writes an evidence receipt.
 *
 * <pre>
 * java --enable-native-access=ALL-UNNAMED -cp target/classes org.dynamisengine.npu.probe.N0Probe \
 *     --fixture fixtures/tiny-mlp/generated --policy cpu-only \
 *     --native-check target/native-tools/npu-native-check --out &lt;dir&gt;
 * </pre>
 *
 * <p>The arm runs the Java route and the independent Swift caller (in its own process) under the
 * same policy, compares their outputs bitwise, and records digests, versions, layouts, copies
 * and the placement record. It does not measure time or energy, and it cannot observe placement.
 */
public final class N0Probe {

    private N0Probe() {
    }

    public static void main(String[] args) throws Exception {
        Map<String, String> options = parse(args);
        Path fixture = Path.of(required(options, "--fixture"));
        ComputePolicy policy = ComputePolicy.fromId(required(options, "--policy"));
        Path nativeCheck = Path.of(required(options, "--native-check"));
        Path out = Path.of(required(options, "--out"));
        Files.createDirectories(out.resolve("java"));
        Map<String, Object> receipt = run(fixture, policy, nativeCheck, out);
        Files.writeString(out.resolve("receipt.json"), Json.write(receipt));
        System.out.println(Json.write(receipt.get("decision")));
        if (!Boolean.TRUE.equals(((Map<?, ?>) receipt.get("decision")).get("bridge_agreement"))) {
            System.exit(1);
        }
    }

    @SuppressWarnings("unchecked")
    static Map<String, Object> run(Path fixture, ComputePolicy policy, Path nativeCheck, Path out) throws Exception {
        Map<String, Object> manifest = Json.parseObject(Files.readString(fixture.resolve("fixture.json")));
        Path asset = fixture.resolve((String) manifest.get("asset"));
        String function = (String) manifest.get("function");

        Map<String, Object> receipt = new LinkedHashMap<>();
        receipt.put("schema", 2L);
        receipt.put("kind", "dynamisnpu-n0-arm");
        receipt.put("invocation_id", java.util.UUID.randomUUID().toString());
        receipt.put("recorded_at", Instant.now().toString());
        // F9 (N1 part): the loaded bridge's verified identity. The source revision and run
        // intervals remain with the external manifest until N4a.
        BridgeIdentity bridge = NpuRuntime.libraryIdentity();
        Map<String, Object> identity = new LinkedHashMap<>();
        identity.put("abi", (long) bridge.abi());
        identity.put("features", bridge.featureNames());
        identity.put("library_sha256", bridge.sha256());
        identity.put("digest_pinned", bridge.digestPinned());
        identity.put("source", bridge.source());
        receipt.put("bridge", identity);
        receipt.put("fixture", manifest.get("fixture"));
        receipt.put("policy", policy.id());
        receipt.put("environment", environment());

        Map<String, Object> digests = new LinkedHashMap<>();
        digests.put("bridge_library", sha256(NpuRuntime.libraryPath()));
        digests.put("native_check", sha256(nativeCheck));
        digests.put("asset_files", treeDigests(asset));
        Map<String, Object> expectedAsset = (Map<String, Object>) manifest.get("asset_files_sha256");
        digests.put("asset_matches_fixture_manifest", expectedAsset.equals(digests.get("asset_files")));
        receipt.put("digests", digests);

        Map<String, Tensor> inputs = new LinkedHashMap<>();
        for (Map<String, Object> spec : (List<Map<String, Object>>) manifest.get("inputs")) {
            inputs.put((String) spec.get("name"), Tensor.of(scalar((String) spec.get("dtype")),
                    longs((List<Object>) spec.get("shape")), Files.readAllBytes(fixture.resolve((String) spec.get("file")))));
        }

        Map<String, Tensor> javaOutputs;
        boolean cleanClose;
        try (NpuModel model = NpuRuntime.load(asset, policy)) {
            PlacementRecord placement = model.placement();
            receipt.put("placement", new Json.Raw(placement.toJson()));
            receipt.put("model_report", new Json.Raw(model.reportJson()));
            try (NpuSession session = model.openSession(function)) {
                javaOutputs = session.run(inputs);
                receipt.put("session_report", new Json.Raw(session.reportJson()));
            }
            cleanClose = true;
        }
        receipt.put("java_copies", Map.of(
                "per_input", "2: Java heap to native scratch (Java), native scratch to Core AI NDArray (bridge)",
                "per_output", "2: Core AI NDArray to native scratch (bridge), native scratch to Java heap (Java)"));
        for (Map.Entry<String, Tensor> e : javaOutputs.entrySet()) {
            Files.write(out.resolve("java").resolve(e.getKey() + ".bin"), e.getValue().bytes());
        }

        Path nativeOut = out.resolve("native");
        String nativeLog = runNative(nativeCheck, fixture, policy, nativeOut);
        receipt.put("native_report", new Json.Raw(Files.readString(nativeOut.resolve("native-report.json"))));

        List<Object> comparisons = new ArrayList<>();
        boolean allIdentical = true;
        for (Map<String, Object> spec : (List<Map<String, Object>>) manifest.get("outputs")) {
            String name = (String) spec.get("name");
            byte[] java = javaOutputs.get(name).bytes();
            byte[] nativeBytes = Files.readAllBytes(nativeOut.resolve(name + ".bin"));
            Map<String, Object> c = new LinkedHashMap<>();
            c.put("output", name);
            c.put("dtype", spec.get("dtype"));
            c.put("bitwise_identical", java.length == nativeBytes.length && java.length > 0
                    && MessageDigest.isEqual(java, nativeBytes));
            c.put("java_sha256", sha256(java));
            c.put("native_sha256", sha256(nativeBytes));
            if ("float32".equals(spec.get("dtype"))) {
                c.put("max_abs_java_vs_native", maxAbsF32(java, nativeBytes));
                c.put("max_abs_java_vs_float64_reference",
                        maxAbsVsF64(java, Files.readAllBytes(fixture.resolve((String) spec.get("reference")))));
            } else {
                c.put("equal_to_reference",
                        MessageDigest.isEqual(java, Files.readAllBytes(fixture.resolve((String) spec.get("reference")))));
            }
            allIdentical &= (Boolean) c.get("bitwise_identical");
            comparisons.add(c);
        }
        receipt.put("agreement", Map.of(
                "declared_tolerance", "bitwise identical between the Java route and the native Swift caller "
                        + "under the same policy; the float64 reference is a sanity check only",
                "outputs", comparisons));

        Map<String, Object> decision = new LinkedHashMap<>();
        decision.put("bridge_agreement", allIdentical);
        decision.put("reproducible_loading", digests.get("asset_matches_fixture_manifest"));
        decision.put("ownership_recorded", true);
        decision.put("safe_cleanup", cleanClose);
        decision.put("placement_evidence", "requested only; observed execution not available in process");
        decision.put("classification", allIdentical && cleanClose
                ? (policy == ComputePolicy.CPU_ONLY ? "bridge feasibility: CPU control arm passes"
                        : "bridge feasibility only: hardware placement unresolved")
                : "bridge feasibility not shown");
        receipt.put("decision", decision);
        receipt.put("native_log_tail", tail(nativeLog, 2000));
        return receipt;
    }

    private static Map<String, Object> environment() throws IOException, InterruptedException {
        Map<String, Object> env = new LinkedHashMap<>();
        env.put("runtime", new Json.Raw(NpuRuntime.runtimeInfoJson()));
        env.put("bridge_abi", (long) NpuRuntime.abiVersion());
        env.put("java_version", System.getProperty("java.version"));
        env.put("java_vendor", System.getProperty("java.vendor"));
        env.put("java_vm", System.getProperty("java.vm.name") + " " + System.getProperty("java.vm.version"));
        env.put("os_arch", System.getProperty("os.arch"));
        env.put("sdk_version", command("xcrun", "--show-sdk-version"));
        env.put("sdk_build", command("xcrun", "--show-sdk-build-version"));
        env.put("swift_version", command("xcrun", "swift", "--version"));
        env.put("hardware_model", command("sysctl", "-n", "hw.model"));
        env.put("cpu_brand", command("sysctl", "-n", "machdep.cpu.brand_string"));
        return env;
    }

    private static String command(String... argv) throws IOException, InterruptedException {
        Process process = new ProcessBuilder(argv).redirectErrorStream(true).start();
        String output = new String(process.getInputStream().readAllBytes()).strip();
        return process.waitFor(30, TimeUnit.SECONDS) && process.exitValue() == 0 ? output : "unavailable: " + output;
    }

    private static String runNative(Path tool, Path fixture, ComputePolicy policy, Path out)
            throws IOException, InterruptedException {
        Process process = new ProcessBuilder(tool.toString(), "run", fixture.toString(), policy.id(), out.toString())
                .redirectErrorStream(true).start();
        String log = new String(process.getInputStream().readAllBytes());
        if (!process.waitFor(300, TimeUnit.SECONDS) || process.exitValue() != 0) {
            throw new IllegalStateException("native comparator failed:\n" + log);
        }
        return log;
    }

    private static Map<String, Object> treeDigests(Path root) throws IOException {
        Map<String, Object> digests = new LinkedHashMap<>();
        try (Stream<Path> files = Files.walk(root)) {
            for (Path file : files.filter(Files::isRegularFile).sorted().toList()) {
                digests.put(root.relativize(file).toString(), sha256(file));
            }
        }
        return digests;
    }

    private static String sha256(Path file) throws IOException {
        return sha256(Files.readAllBytes(file));
    }

    private static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static double maxAbsF32(byte[] a, byte[] b) {
        var fa = ByteBuffer.wrap(a).order(ByteOrder.nativeOrder()).asFloatBuffer();
        var fb = ByteBuffer.wrap(b).order(ByteOrder.nativeOrder()).asFloatBuffer();
        double worst = 0;
        for (int i = 0; i < Math.min(fa.limit(), fb.limit()); i++) {
            worst = Math.max(worst, Math.abs((double) fa.get(i) - fb.get(i)));
        }
        return worst;
    }

    private static double maxAbsVsF64(byte[] f32, byte[] f64) {
        var fa = ByteBuffer.wrap(f32).order(ByteOrder.nativeOrder()).asFloatBuffer();
        var fb = ByteBuffer.wrap(f64).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer();
        double worst = 0;
        for (int i = 0; i < Math.min(fa.limit(), fb.limit()); i++) {
            worst = Math.max(worst, Math.abs(fa.get(i) - fb.get(i)));
        }
        return worst;
    }

    private static ScalarType scalar(String dtype) {
        return switch (dtype) {
            case "float32" -> ScalarType.FLOAT32;
            case "int32" -> ScalarType.INT32;
            case "float16" -> ScalarType.FLOAT16;
            default -> throw new IllegalArgumentException("unsupported fixture dtype " + dtype);
        };
    }

    private static long[] longs(List<Object> values) {
        return values.stream().mapToLong(v -> ((Number) v).longValue()).toArray();
    }

    private static String tail(String text, int max) {
        return text.length() <= max ? text : text.substring(text.length() - max);
    }

    private static Map<String, String> parse(String[] args) {
        Map<String, String> options = new LinkedHashMap<>();
        for (int i = 0; i + 1 < args.length; i += 2) {
            options.put(args[i], args[i + 1]);
        }
        return options;
    }

    private static String required(Map<String, String> options, String name) {
        String value = options.get(name);
        if (value == null) {
            System.err.println("usage: N0Probe --fixture <dir> --policy <" + policies()
                    + "> --native-check <path> --out <dir>");
            System.exit(2);
        }
        return value;
    }

    private static String policies() {
        StringBuilder out = new StringBuilder();
        for (ComputePolicy p : ComputePolicy.values()) {
            out.append(out.isEmpty() ? "" : "|").append(p.id());
        }
        return out.toString();
    }
}
