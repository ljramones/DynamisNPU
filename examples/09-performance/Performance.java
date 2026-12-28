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
            System.err.println("Fixture not found at " + fixture + " (see docs/Getting-Started.md, step 3)");
            System.exit(2);
        }
        Map<String, Tensor> inputs = Map.of("x", Tensor.of(ScalarType.FLOAT32, new long[] {1, 16, 64},
                Files.readAllBytes(fixture.resolve("x.f32"))));
        int[] expected = new int[16];
        ByteBuffer.wrap(Files.readAllBytes(fixture.resolve("top.reference.i32"))).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(expected);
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
}
