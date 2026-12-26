package org.dynamisengine.npu;

import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.dynamisengine.npu.internal.Json;

/** The tiny-mlp fixture and the native comparator, as the build provides them. */
final class Fixture {

    static final long[] X_SHAPE = {1, 16, 64};
    static final long[] Y_SHAPE = {1, 16, 32};
    static final long[] TOP_SHAPE = {1, 16, 1};

    private Fixture() {
    }

    /** Whether the build declared that the native bridge must be present (F10). */
    static boolean bridgeExpected() {
        return Boolean.getBoolean("dynamisnpu.bridge.expected");
    }

    /**
     * Skips when the bridge is absent, unless the build expects it: then absence fails the test
     * with the typed reason, so a missing bridge can never pass as a skipped suite (F10).
     */
    static void assumeBridge() {
        if (!NpuRuntime.isAvailable() && bridgeExpected()) {
            fail("the native bridge is expected but unavailable: "
                    + NpuRuntime.unavailableReason().map(Throwable::getMessage).orElse("no reason recorded"));
        }
        assumeTrue(NpuRuntime.isAvailable(), "native bridge not available on this host");
    }

    static Path dir() {
        return Path.of(System.getProperty("dynamisnpu.fixture.dir", "fixtures/tiny-mlp/generated"));
    }

    static Path asset() {
        return dir().resolve("tiny-mlp.aimodel");
    }

    static Map<String, Object> manifest() {
        return Json.parseObject(read("fixture.json"));
    }

    static Tensor x() {
        return Tensor.of(ScalarType.FLOAT32, X_SHAPE, bytes("x.f32"));
    }

    static double[] yReference() {
        double[] values = new double[512];
        ByteBuffer.wrap(bytes("y.reference.f64")).order(ByteOrder.LITTLE_ENDIAN).asDoubleBuffer().get(values);
        return values;
    }

    static int[] topReference() {
        int[] values = new int[16];
        ByteBuffer.wrap(bytes("top.reference.i32")).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer().get(values);
        return values;
    }

    static byte[] bytes(String name) {
        try {
            return Files.readAllBytes(dir().resolve(name));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static String read(String name) {
        try {
            return Files.readString(dir().resolve(name));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    static Path nativeCheck() {
        Path tool = Path.of(System.getProperty("dynamisnpu.native.tools", "target/native-tools"))
                .resolve("npu-native-check");
        assumeTrue(Files.isExecutable(tool), "native comparator not built: " + tool);
        return tool;
    }

    /** Runs the independent Swift comparator in its own process and returns its output directory. */
    static Path runNativeComparator(ComputePolicy policy, Path out) throws IOException, InterruptedException {
        Process process = new ProcessBuilder(List.of(nativeCheck().toString(), "run", dir().toString(), policy.id(),
                out.toString())).redirectErrorStream(true).start();
        String log = new String(process.getInputStream().readAllBytes());
        if (!process.waitFor(120, TimeUnit.SECONDS) || process.exitValue() != 0) {
            throw new IllegalStateException("native comparator failed: " + log);
        }
        return out;
    }
}
