import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuException.Code;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.Prediction;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;

/**
 * Lesson 07: handle errors and recover.
 *
 * <p>{@code predict} reports a refused request as a status with no outputs. The lower-level calls
 * ({@code setInput}, {@code output}, {@code openSession}, {@code prepare}) throw an
 * {@link NpuException} whose {@code code()} says what went wrong. Each case below must give
 * exactly the documented code, and the session must still work afterwards.
 *
 * <p>Usage: {@code ErrorHandling [fixture-dir]} (default {@code fixture}).
 */
public final class ErrorHandling {
    static boolean ok = true;

    public static void main(String[] args) throws IOException {
        Path fixture = Path.of(args.length > 0 ? args[0] : "fixture");
        if (!Files.isRegularFile(fixture.resolve("x.f32")) || !Files.isDirectory(fixture.resolve("tiny-mlp.aimodel"))) {
            System.err.println("Fixture not found at " + fixture + " (see \"Get the test model\" in docs/Getting-Started.md)");
            System.exit(2);
        }
        long[] shape = {1, 16, 64};
        // Check the input file before anything is loaded: exactly 1,024 finite float32 values.
        byte[] input = read(fixture, "x.f32", 16 * 64, Float.BYTES);
        finiteFloats(input, "x.f32");
        Tensor x = Tensor.of(ScalarType.FLOAT32, shape, input);
        Tensor zeros = Tensor.ofFloat32(shape, new float[16 * 64]);
        ModelArtifact artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));

        // A tensor whose bytes do not fit its shape is rejected by Java before any native call.
        try {
            Tensor.of(ScalarType.FLOAT32, shape, new byte[100]);
            report("byte count that does not fit the shape", "accepted", "IllegalArgumentException");
        } catch (IllegalArgumentException e) {
            report("byte count that does not fit the shape", "IllegalArgumentException", "IllegalArgumentException");
        }
        // An unenforceable policy is refused before the model is loaded.
        expect("prepare with require-neural-engine", Code.POLICY_REFUSED, () -> artifact.prepare(ComputePolicy.REQUIRE_NEURAL_ENGINE));

        try (NpuModel model = artifact.prepare(ComputePolicy.CPU_ONLY)) {
            expect("open an undeclared function", Code.NOT_FOUND, () -> model.openSession("absent"));
            NpuSession session = model.openSession("main");
            Prediction good = session.predict(Map.of("x", x));
            report("valid request", good.status().name(), "OK");

            // Refused requests: a typed status and no outputs (never a previous result).
            status(session, "missing input", Map.of(), Code.INVALID_ARGUMENT);
            status(session, "undeclared extra input z", Map.of("x", x, "z", x), Code.NOT_FOUND);
            status(session, "int32 data for a float32 input", Map.of("x", Tensor.ofInt32(shape, new int[16 * 64])), Code.TYPE_MISMATCH);
            status(session, "shape [1, 16, 32] for [1, 16, 64]", Map.of("x", Tensor.ofFloat32(new long[] {1, 16, 32}, new float[512])), Code.SHAPE_MISMATCH);

            // Lower-level calls throw. Names are exact and case-sensitive.
            expect("setInput on X (wrong case)", Code.NOT_FOUND, () -> session.setInput("X", x));
            expect("read an undeclared output", Code.NOT_FOUND, () -> session.output("absent"));
            expect("close the model while a session is open", Code.BUSY, model::close);

            // Recovery: the same session accepts valid requests again and uses only the new input.
            Prediction other = session.predict(Map.of("x", zeros));
            Prediction again = session.predict(Map.of("x", x));
            boolean fresh = other.status() == Code.OK && !other.outputs().get("y").equals(good.outputs().get("y"));
            boolean same = again.status() == Code.OK && again.outputs().equals(good.outputs());
            report("recovery: a different input gives a different result", String.valueOf(fresh), "true");
            report("recovery: the first input gives the first result again", String.valueOf(same), "true");

            session.close();
            expect("predict on a closed session", Code.CLOSED, () -> session.predict(Map.of("x", x)));
        }
        if (!ok) {
            System.err.println("FAIL: an error outcome differed from the documented one");
            System.exit(1);
        }
        System.out.println("PASS: every error gave its documented outcome and the session recovered");
    }

    static void status(NpuSession session, String what, Map<String, Tensor> request, Code expected) {
        Prediction p = session.predict(request);
        boolean empty = p.outputs().isEmpty();
        report(what, p.status() + (empty ? "" : " WITH OUTPUTS"), expected.name());
    }

    static void expect(String what, Code expected, Runnable call) {
        try {
            call.run();
            report(what, "no error", expected.name());
        } catch (NpuException e) {
            report(what, e.code().name(), expected.name());
        }
    }

    static void report(String what, String actual, String expected) {
        boolean pass = actual.equals(expected);
        ok &= pass;
        System.out.printf("%-52s %s%s%n", what, actual, pass ? "" : "   (expected " + expected + ")");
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
