import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;

/**
 * Lesson 09: measure latency carefully. Educational only: the numbers depend on the machine and
 * its load, carry no threshold and rank no device.
 *
 * <p>Timed boundary: from just before {@code session.run(inputs)} to just after it returns. That
 * includes copying the input in, the model call and copying both outputs back to the Java heap.
 * It excludes loading the model, opening the session and checking the result.
 *
 * <p>Usage: {@code Performance [fixture-dir] [repetitions] [policy-id]}
 * (defaults {@code fixture}, 200, {@code cpu-only}).
 */
public final class Performance {
    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        int reps = args.length > 1 ? Integer.parseInt(args[1]) : 200;
        ComputePolicy policy = ComputePolicy.fromId(args.length > 2 ? args[2] : "cpu-only");
        if (reps < 10 || reps > 10_000) throw new IllegalArgumentException("repetitions must be 10 to 10,000");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }
        // Check the fixture files before anything is loaded: exact sizes, finite inputs, valid winners.
        byte[] input = read(fixture, "x.f32", 16 * 64, Float.BYTES);
        finiteFloats(input, "x.f32");
        int[] expected = winners(read(fixture, "top.reference.i32", 16, Integer.BYTES), "top.reference.i32");
        Map<String, Tensor> inputs = Map.of("x", Tensor.of(ScalarType.FLOAT32, new long[] {1, 16, 64}, input));
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));

        long t0 = System.nanoTime();                       // monotonic clock; never wall time
        try (NpuModel model = artifact.prepare(policy); NpuSession session = model.openSession("main")) {
            long setup = System.nanoTime() - t0;

            long t1 = System.nanoTime();
            Map<String, Tensor> out = session.run(inputs);   // first call: may include one-time work
            long first = System.nanoTime() - t1;
            verify(out, expected);

            int warmup = Math.min(50, reps / 4);
            for (int i = 0; i < warmup; i++) verify(session.run(inputs), expected);

            long[] samples = new long[reps];
            for (int i = 0; i < reps; i++) {
                long start = System.nanoTime();
                out = session.run(inputs);
                samples[i] = System.nanoTime() - start;
                verify(out, expected);                       // consume every result, outside the timed region
            }
            Arrays.sort(samples);
            System.out.println("Policy " + policy.id() + "; placement unknown. Illustrative values for this run only.");
            System.out.printf("Setup (prepare + open session): %.2f ms%n", setup / 1e6);
            System.out.printf("First call:                     %.1f us%n", first / 1e3);
            System.out.printf("Steady calls (%d after %d warm-up): median %.1f us, p90 %.1f us, p99 %.1f us, max %.1f us%n",
                    reps, warmup, us(samples, 0.50), us(samples, 0.90), us(samples, 0.99), samples[reps - 1] / 1e3);
        }
        System.out.println("PASS: every timed result was checked against the reference winners");
    }

    /** Nearest-rank percentile of sorted samples, in microseconds. */
    static double us(long[] sorted, double q) {
        int rank = (int) Math.ceil(q * sorted.length);
        return sorted[Math.max(0, rank - 1)] / 1e3;
    }

    static void verify(Map<String, Tensor> out, int[] expected) {
        if (!Arrays.equals(out.get("top").toIntArray(), expected)) {
            System.err.println("FAIL: a timed call returned different winners");
            System.exit(1);
        }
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
