import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.Prediction;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;

/**
 * Lesson 08: read a prediction's receipt.
 *
 * <p>Every {@code predict} call returns a JSON receipt (schema {@code dynamisnpu.prediction/2}). It
 * records who asked for what and with which exact build, and the copies made. It holds no input or
 * output values. It cannot say which processor ran the call: those fields stay {@code unknown}.
 * Check the schema before reading any field, and keep the original text if you store receipts.
 *
 * <p>Usage: {@code ExecutionReceipts [fixture-dir]} (default {@code fixture}).
 */
public final class ExecutionReceipts {
    static final String SCHEMA = "dynamisnpu.prediction/2";

    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }
        // Check the input file before anything is loaded: exactly 1,024 finite float32 values.
        byte[] input = read(fixture, "x.f32", 16 * 64, Float.BYTES);
        finiteFloats(input, "x.f32");
        Tensor x = Tensor.of(ScalarType.FLOAT32, new long[] {1, 16, 64}, input);
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        Prediction first, second;
        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY); NpuSession session = model.openSession("main")) {
            first = session.predict(Map.of("x", x));
            second = session.predict(Map.of("x", x));
        }
        String r = first.receiptJson();

        // 1. Recognize the schema before interpreting anything else.
        String schema = field(r, null, "schema");
        if (!SCHEMA.equals(schema)) {
            System.out.println("Unrecognized receipt schema " + schema + ": stored as opaque evidence, not interpreted.");
            System.exit(1);
        }
        boolean ok = first.status() == NpuException.Code.OK;

        // 2. Identity: every call has its own id; the build and model identities are fixed.
        String id = field(r, null, "invocation_id");
        ok &= id.matches("[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}");
        ok &= !id.equals(field(second.receiptJson(), null, "invocation_id"));
        System.out.println("Schema:          " + schema);
        System.out.println("Status / stage:  " + field(r, null, "status") + " / " + field(r, null, "stage"));
        System.out.println("Invocation id:   a UUID, different for each call (" + (ok ? "checked" : "NOT unique") + ")");
        System.out.println("Library commit:  " + field(r, null, "candidate"));
        System.out.println("Library JAR:     " + field(r, null, "jar_sha256"));
        System.out.println("Native bridge:   " + field(r, null, "bridge_sha256") + " (ABI " + field(r, null, "bridge_abi") + ")");
        System.out.println("Model content:   " + field(r, null, "artifact_sha256"));
        System.out.println("Function:        " + field(r, null, "function"));
        ok &= field(r, null, "artifact_sha256").equals(artifact.sha256());

        // 3. Policy: what was requested and what was enforced.
        System.out.println("Policy:          requested " + field(r, "policy", "requested") + ", effective " + field(r, "policy", "effective"));
        System.out.println("Placement:       permitted " + list(r, "placement", "permitted_units") + ", planned "
                + field(r, "placement", "planned_placement") + ", observed " + field(r, "placement", "observed_placement")
                + ", evidence " + field(r, "placement", "evidence_source"));
        System.out.println("Neural Engine attribution: " + first.evidenceOutcome(Prediction.EvidenceRequirement.ATTRIBUTABLE_NEURAL_ENGINE));
        ok &= field(r, "placement", "observed_placement").equals("unknown");

        // 4. Copies at the bridge boundary during this call; the provider's own internal copies are unknown.
        System.out.println("Copies:          " + field(r, "transfers_delta", "completed") + " transfers, "
                + field(r, "transfers_delta", "logicalBytes") + " logical bytes, "
                + field(r, "transfers_delta", "javaBytesCopied") + " B copied by Java, "
                + field(r, "transfers_delta", "bridgeBytesCopied") + " B copied by the bridge");
        System.out.println("Timing clock:    " + field(r, "timing", "clock") + " in " + field(r, "timing", "units")
                + "; device execution time " + field(r, "timing", "device_execution"));
        System.out.println("Receipt:         " + r.length() + " characters, SHA-256 " + first.receiptSha256());
        ok &= !r.contains(System.getProperty("user.home"));
        System.out.println("Contains your home directory path: " + r.contains(System.getProperty("user.home")));

        if (!ok) {
            System.err.println("FAIL: a receipt check did not pass");
            System.exit(1);
        }
        System.out.println("PASS: receipt recognized and read; placement reported as unknown");
    }

    /** A string or number value. Looks after {@code section} when given. Suits this known document; use a JSON library for real work. */
    static String field(String json, String section, String key) {
        int from = section == null ? 0 : json.indexOf("\"" + section + "\"");
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*(\"([^\"]*)\"|-?[0-9.]+)").matcher(json);
        if (from < 0 || !m.find(from)) return "(absent)";
        return m.group(2) != null ? m.group(2) : m.group(1);
    }

    static String list(String json, String section, String key) {
        int from = section == null ? 0 : json.indexOf("\"" + section + "\"");
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]").matcher(json);
        return from >= 0 && m.find(from) ? "[" + m.group(1).replace("\"", "").replaceAll("\\s+", "") + "]" : "(absent)";
    }

    /** Reads a fixture file that must hold exactly {@code count} values of {@code width} bytes: no more, no fewer, no partial value. */
    static byte[] read(Path fixture, String name, int count, int width) throws IOException {
        Path file = fixture.resolve(name);
        if (!Files.isRegularFile(file)) reject(name + " is missing");
        byte[] raw = Files.readAllBytes(file);
        if (raw.length != count * width) reject(name + " holds " + raw.length + " bytes, not " + count * width + " (" + count + " values)");
        return raw;
    }

    static float[] finiteFloats(byte[] raw, String name) {
        float[] out = new float[raw.length / Float.BYTES];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        for (int i = 0; i < out.length; i++) if (!Float.isFinite(out[i])) reject(name + " value " + i + " is " + out[i]);
        return out;
    }

    static void reject(String why) {
        System.err.println("Fixture rejected: " + why + " (see \"Get the test model\" in docs/Getting-Started.md)");
        System.exit(2);
    }
}
