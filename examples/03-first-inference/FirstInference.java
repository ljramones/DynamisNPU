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

    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see docs/Getting-Started.md, step 3)");
            System.exit(2);
        }

        // The input file holds 1 x 16 x 64 little-endian float32 values.
        Tensor x = Tensor.of(ScalarType.FLOAT32, new long[] {1, 16, 64}, Files.readAllBytes(fixture.resolve("x.f32")));

        Prediction prediction;
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            prediction = session.predict(Map.of("x", x));
        }
        // Outputs are owned Java copies: they stay valid after the session and model are closed.
        if (prediction.status() != NpuException.Code.OK) fail("prediction status " + prediction.status());

        Tensor y = prediction.outputs().get("y");
        Tensor top = prediction.outputs().get("top");
        System.out.println("Status: " + prediction.status());
        System.out.println("y   " + y.type() + " " + y.shapeList() + "  (16 rows of 32 scores)");
        System.out.println("top " + top.type() + " " + top.shapeList() + "  (winning index per row)");

        float[] scores = y.toFloatArray();
        double[] reference = doubles(Files.readAllBytes(fixture.resolve("y.reference.f64")));
        int[] winners = top.toIntArray();
        int[] expectedWinners = ints(Files.readAllBytes(fixture.resolve("top.reference.i32")));

        double maxError = 0;
        for (int i = 0; i < scores.length; i++) {
            if (!Float.isFinite(scores[i])) fail("non-finite score at index " + i);
            maxError = Math.max(maxError, Math.abs(scores[i] - reference[i]));
        }
        int agree = 0;
        for (int row = 0; row < 16; row++) if (winners[row] == expectedWinners[row]) agree++;

        System.out.println("First row winners: " + winners[0] + ", " + winners[1] + ", " + winners[2] + ", " + winners[3] + ", ...");
        System.out.printf("Largest difference from the float64 reference: %.1e (bound %.0e)%n", maxError, ATOL);
        System.out.println("Winners matching the reference: " + agree + " of 16");
        if (maxError > ATOL || agree != 16) fail("result outside the reference bound");
        System.out.println("PASS: first prediction matches the reference");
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

    static void fail(String why) {
        System.err.println("FAIL: " + why);
        System.exit(1);
    }
}
