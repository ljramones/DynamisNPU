import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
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
 * Lesson 06: reuse one prepared model and session for several inputs.
 *
 * <p>A session is a reusable resource, not a memory: tiny-mlp declares no state, so each
 * prediction depends only on its own input. Reuse saves loading and specializing the model and
 * creating the session again; it does not carry anything from one call into the next.
 *
 * <p>Usage: {@code SessionReuse [fixture-dir]} (default {@code fixture}).
 */
public final class SessionReuse {
    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }
        // Check the input file before anything is loaded: exactly 1,024 finite float32 values.
        float[] base = finiteFloats(read(fixture, "x.f32", 16 * 64, Float.BYTES), "x.f32");
        long[] shape = {1, 16, 64};
        // Three different valid inputs: the fixture input, the same values halved, and their negation.
        List<Tensor> inputs = List.of(Tensor.ofFloat32(shape, base), Tensor.ofFloat32(shape, scaled(base, 0.5f)),
                Tensor.ofFloat32(shape, scaled(base, -1f)));
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        boolean ok = true;

        // One model, one session, four calls: inputs A, B, C, then A again.
        List<Tensor> reusedY = new ArrayList<>();
        NpuSession kept;
        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY); NpuSession session = model.openSession("main")) {
            System.out.println("Declared state: " + (session.signature().states().isEmpty() ? "none (stateless)" : session.signature().states()));
            for (int i : new int[] {0, 1, 2, 0}) {
                Prediction p = session.predict(Map.of("x", inputs.get(i)));
                ok &= p.status() == NpuException.Code.OK;
                reusedY.add(p.outputs().get("y"));
            }
            kept = session;
        }
        System.out.println("Session closed: " + kept.isClosed());

        // The same inputs, each in a brand-new model and session.
        for (int i = 0; i < 3; i++) {
            Tensor fresh;
            try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY); NpuSession session = model.openSession("main")) {
                fresh = session.predict(Map.of("x", inputs.get(i))).outputs().get("y");
            }
            boolean same = fresh != null && fresh.equals(reusedY.get(i));
            System.out.println("Input " + "ABC".charAt(i) + ": reused session equals fresh session bit for bit: " + same);
            ok &= same;
        }
        boolean repeat = reusedY.get(3).equals(reusedY.get(0));
        boolean distinct = !reusedY.get(0).equals(reusedY.get(1)) && !reusedY.get(1).equals(reusedY.get(2));
        System.out.println("Input A again after B and C gives the first result: " + repeat);
        System.out.println("Different inputs give different results: " + distinct);
        ok &= repeat && distinct;

        // Outputs are owned copies: still readable after the session and model are closed.
        System.out.println("First score of the first result, read after close: " + reusedY.get(0).toFloatArray()[0]);
        if (!ok) {
            System.err.println("FAIL: reuse check did not pass");
            System.exit(1);
        }
        System.out.println("PASS: reuse gives the same results as fresh sessions");
    }

    static float[] scaled(float[] values, float factor) {
        float[] out = new float[values.length];
        for (int i = 0; i < values.length; i++) out[i] = values[i] * factor;
        return out;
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
