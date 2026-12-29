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
 * Lesson 03: the first prediction. Runs tiny-mlp CPU-only on its fixed input and checks the
 * result against the fixture's independently computed float64 reference.
 *
 * <p>The model computes {@code y = tanh(x W1 + b1) W2 + b2} for 16 rows of 64 values, giving 16 rows
 * of 32 scores, and {@code top = argmax(y)}: the winning score index of each row.
 *
 * <p>Usage: {@code FirstInference [fixture-dir]} (default {@code fixture}).
 */
public final class FirstInference {
    static final double ATOL = 1e-4; // the project's CPU-only acceptance bound for this fixture
    static final int ROWS = 16, INPUTS = 64, SCORES = 32;

    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }

        // Check the fixture files before anything is loaded: exact sizes, finite values, valid winners.
        // The input file holds 1 x 16 x 64 little-endian float32 values.
        byte[] input = read(fixture, "x.f32", ROWS * INPUTS, Float.BYTES);
        finiteFloats(input, "x.f32");
        double[] reference = finiteDoubles(read(fixture, "y.reference.f64", ROWS * SCORES, Double.BYTES), "y.reference.f64");
        int[] expectedWinners = winners(read(fixture, "top.reference.i32", ROWS, Integer.BYTES), "top.reference.i32");
        Tensor x = Tensor.of(ScalarType.FLOAT32, new long[] {1, ROWS, INPUTS}, input);

        Prediction prediction;
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            prediction = session.predict(Map.of("x", x));
        }
        // Outputs are owned Java copies: they stay valid after the session and model are closed.
        if (prediction.status() != NpuException.Code.OK) fail("prediction status " + prediction.status());
        if (!prediction.outputs().keySet().equals(Set.of("y", "top"))) fail("unexpected outputs " + prediction.outputs().keySet());

        Tensor y = prediction.outputs().get("y");
        Tensor top = prediction.outputs().get("top");
        if (y.type() != ScalarType.FLOAT32 || !y.shapeList().equals(List.of(1L, (long) ROWS, (long) SCORES))) fail("y is " + y.type() + " " + y.shapeList());
        if (top.type() != ScalarType.INT32 || !top.shapeList().equals(List.of(1L, (long) ROWS, 1L))) fail("top is " + top.type() + " " + top.shapeList());
        System.out.println("Status: " + prediction.status());
        System.out.println("y   " + y.type() + " " + y.shapeList() + "  (16 rows of 32 scores)");
        System.out.println("top " + top.type() + " " + top.shapeList() + "  (winning index per row)");

        float[] scores = y.toFloatArray();
        int[] winners = top.toIntArray();
        if (scores.length != reference.length || winners.length != ROWS) fail(scores.length + " scores and " + winners.length + " winners");

        // A NaN never passes: every difference must be finite, and "within" is tested as err <= ATOL, which is false for NaN.
        double maxError = 0;
        int outside = 0;
        for (int i = 0; i < scores.length; i++) {
            double err = Math.abs(scores[i] - reference[i]);
            if (!Float.isFinite(scores[i]) || !Double.isFinite(err)) fail("non-finite score at index " + i);
            if (!(err <= ATOL)) outside++;
            maxError = Math.max(maxError, err);
        }
        int agree = 0;
        for (int row = 0; row < ROWS; row++) {
            if (winners[row] < 0 || winners[row] >= SCORES) fail("winner index " + winners[row] + " in row " + row);
            if (winners[row] == expectedWinners[row]) agree++;
        }

        System.out.println("First row winners: " + winners[0] + ", " + winners[1] + ", " + winners[2] + ", " + winners[3] + ", ...");
        System.out.printf("Largest difference from the float64 reference: %.1e (bound %.0e)%n", maxError, ATOL);
        System.out.println("Winners matching the reference: " + agree + " of 16");
        if (outside != 0 || agree != ROWS) fail("result outside the reference bound (" + outside + " scores outside)");
        System.out.println("PASS: first prediction matches the reference");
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
        for (int i = 0; i < out.length; i++) if (out[i] < 0 || out[i] >= SCORES) reject(name + " row " + i + " names score " + out[i]);
        return out;
    }

    static void reject(String why) {
        System.err.println("Fixture rejected: " + why + " (see \"Get the test model\" in docs/Getting-Started.md)");
        System.exit(2);
    }

    static void fail(String why) {
        System.err.println("FAIL: " + why);
        System.exit(1);
    }
}
