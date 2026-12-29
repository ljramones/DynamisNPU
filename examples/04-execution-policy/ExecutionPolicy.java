import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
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
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }
        // Check the fixture files before anything is loaded: exact sizes, finite values, valid winners.
        byte[] input = read(fixture, "x.f32", 16 * 64, Float.BYTES);
        finiteFloats(input, "x.f32");
        Tensor x = Tensor.of(ScalarType.FLOAT32, new long[] {1, 16, 64}, input);
        double[] reference = finiteDoubles(read(fixture, "y.reference.f64", 16 * 32, Double.BYTES), "y.reference.f64");
        int[] expectedWinners = winners(read(fixture, "top.reference.i32", 16, Integer.BYTES), "top.reference.i32");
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
        Tensor yt = p.outputs().get("y"), topt = p.outputs().get("top");
        if (!p.outputs().keySet().equals(Set.of("y", "top")) || yt.type() != ScalarType.FLOAT32 || topt.type() != ScalarType.INT32
                || !yt.shapeList().equals(List.of(1L, 16L, 32L)) || !topt.shapeList().equals(List.of(1L, 16L, 1L))) {
            System.out.println(policy.id() + ": unexpected outputs " + p.outputs().keySet());
            return false;
        }
        float[] y = yt.toFloatArray();
        int[] winners = topt.toIntArray();
        // A NaN never passes: "within" is tested as err <= bound, which is false for NaN.
        double maxError = 0;
        boolean within = y.length == reference.length && winners.length == 16;
        for (int i = 0; within && i < y.length; i++) {
            double err = Math.abs(y[i] - reference[i]);
            maxError = Math.max(maxError, err);
            within &= Float.isFinite(y[i]) && Double.isFinite(err) && err <= atol + rtol * Math.abs(reference[i]);
        }
        int agree = 0;
        for (int row = 0; within && row < 16; row++) {
            within &= winners[row] >= 0 && winners[row] < 32;
            if (winners[row] == expectedWinners[row]) agree++;
        }
        System.out.printf("%s: fallback permitted %s, max difference %.1e (bound %s + %s*|ref|), winners %d/16, observed placement %s%n",
                policy.id(), policy.permitsFallback(), maxError, atol, rtol, agree, observed);
        return within && agree == 16;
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

    static double[] finiteDoubles(byte[] raw, String name) {
        double[] out = new double[raw.length / Double.BYTES];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(out);
        for (int i = 0; i < out.length; i++) if (!Double.isFinite(out[i])) reject(name + " value " + i + " is " + out[i]);
        return out;
    }

    /** Reference winners: one score index, 0 to 31, per row. */
    static int[] winners(byte[] raw, String name) {
        int[] out = new int[raw.length / Integer.BYTES];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(out);
        for (int i = 0; i < out.length; i++) if (out[i] < 0 || out[i] >= 32) reject(name + " row " + i + " names score " + out[i]);
        return out;
    }

    static void reject(String why) {
        System.err.println("Fixture rejected: " + why + " (see \"Get the test model\" in docs/Getting-Started.md)");
        System.exit(2);
    }
}
