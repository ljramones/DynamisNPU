import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.Prediction;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;

/**
 * Lesson 04: execution policy. Runs the same input CPU-only and with a Neural Engine preference,
 * checks each against the reference with the bound that applies to it, and shows that a
 * restriction Core AI cannot enforce is refused before any model is loaded.
 *
 * <p>Usage: {@code ExecutionPolicy [fixture-dir]} (default {@code fixture}).
 */
public final class ExecutionPolicy {
    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see docs/Getting-Started.md, step 3)");
            System.exit(2);
        }
        Tensor x = Tensor.of(ScalarType.FLOAT32, new long[] {1, 16, 64}, Files.readAllBytes(fixture.resolve("x.f32")));
        double[] reference = doubles(Files.readAllBytes(fixture.resolve("y.reference.f64")));
        int[] expectedWinners = ints(Files.readAllBytes(fixture.resolve("top.reference.i32")));
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));

        // CPU-only is enforced: Core AI may use only the CPU, at full float32 precision.
        // A preference permits fallback: Core AI may run any part on the Neural Engine, GPU or CPU,
        // possibly at reduced internal precision, so its bound is wider.
        boolean ok = check(artifact, ComputePolicy.CPU_ONLY, x, reference, expectedWinners, 1e-4, 0);
        ok &= check(artifact, ComputePolicy.PREFER_NEURAL_ENGINE, x, reference, expectedWinners, 0.035, 0.0005);

        // Restrictions Core AI cannot enforce are refused, never silently weakened to a preference.
        for (ComputePolicy policy : new ComputePolicy[] {ComputePolicy.EXCLUDE_GPU, ComputePolicy.REQUIRE_NEURAL_ENGINE}) {
            try (NpuModel unexpected = artifact.prepare(policy)) {
                System.out.println(policy.id() + ": accepted (unexpected), placement " + unexpected.placement().requestedPolicy());
                ok = false;
            } catch (NpuException e) {
                System.out.println(policy.id() + ": refused with " + e.code() + " before loading (enforceable: " + policy.isEnforceable() + ")");
                ok &= e.code() == NpuException.Code.POLICY_REFUSED;
            }
        }
        System.out.println("Equal or close results do not show where the work ran: placement stays unknown.");
        if (!ok) {
            System.err.println("FAIL: a policy check did not pass");
            System.exit(1);
        }
        System.out.println("PASS: both policies within their bounds; unenforceable restrictions refused");
    }

    static boolean check(ModelArtifact artifact, ComputePolicy policy, Tensor x, double[] reference, int[] expectedWinners,
                         double atol, double rtol) {
        Prediction p;
        String observed;
        try (NpuModel model = artifact.prepare(policy); NpuSession session = model.openSession("main")) {
            p = session.predict(Map.of("x", x));
            observed = model.placement().observedPlacement();
        }
        if (p.status() != NpuException.Code.OK) {
            System.out.println(policy.id() + ": status " + p.status());
            return false;
        }
        float[] y = p.outputs().get("y").toFloatArray();
        int[] winners = p.outputs().get("top").toIntArray();
        double maxError = 0;
        boolean within = true;
        for (int i = 0; i < y.length; i++) {
            double err = Math.abs(y[i] - reference[i]);
            maxError = Math.max(maxError, err);
            within &= Float.isFinite(y[i]) && err <= atol + rtol * Math.abs(reference[i]);
        }
        int agree = 0;
        for (int row = 0; row < 16; row++) if (winners[row] == expectedWinners[row]) agree++;
        System.out.printf("%s: fallback permitted %s, max difference %.1e (bound %s + %s*|ref|), winners %d/16, observed placement %s%n",
                policy.id(), policy.permitsFallback(), maxError, atol, rtol, agree, observed);
        return within && agree == 16;
    }

    static double[] doubles(byte[] raw) {
        double[] out = new double[raw.length / 8];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(out);
        return out;
    }

    static int[] ints(byte[] raw) {
        int[] out = new int[raw.length / 4];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(out);
        return out;
    }
}
