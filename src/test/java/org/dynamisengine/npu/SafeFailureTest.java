package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** N0 step 4: unsupported inputs and incompatible shapes are rejected with typed errors. */
@Tag("model-call")
class SafeFailureTest {

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
    }

    private static NpuException.Code codeOf(Runnable call) {
        try {
            call.run();
        } catch (NpuException e) {
            return e.code();
        }
        throw new AssertionError("expected an NpuException");
    }

    @Test
    void rejectsMissingAndInvalidAssets(@TempDir Path tmp) throws Exception {
        assertThat(codeOf(() -> NpuRuntime.load(tmp.resolve("absent.aimodel"), ComputePolicy.CPU_ONLY)))
                .isEqualTo(NpuException.Code.LOAD_FAILED);
        Path junk = Files.createDirectory(tmp.resolve("junk.aimodel"));
        Files.writeString(junk.resolve("metadata.json"), "{not json");
        assertThat(codeOf(() -> NpuRuntime.load(junk, ComputePolicy.CPU_ONLY)))
                .isEqualTo(NpuException.Code.LOAD_FAILED);
        Path file = Files.writeString(tmp.resolve("file.aimodel"), "plain file");
        assertThat(codeOf(() -> NpuRuntime.load(file, ComputePolicy.CPU_ONLY)))
                .isEqualTo(NpuException.Code.LOAD_FAILED);
    }

    @Test
    void rejectsIncompatibleInputs() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            byte[] bytes = Fixture.x().bytes();
            assertThat(codeOf(() -> session.setInput("x", Tensor.of(ScalarType.INT32, Fixture.X_SHAPE, bytes))))
                    .isEqualTo(NpuException.Code.TYPE_MISMATCH);
            assertThat(codeOf(() -> session.setInput("x", Tensor.of(ScalarType.FLOAT32, new long[] {16, 64}, bytes))))
                    .isEqualTo(NpuException.Code.SHAPE_MISMATCH);
            assertThat(codeOf(() -> session.setInput("x",
                    Tensor.of(ScalarType.FLOAT32, new long[] {1, 8, 128}, bytes))))
                    .isEqualTo(NpuException.Code.SHAPE_MISMATCH);
            assertThat(codeOf(() -> session.setInput("x",
                    Tensor.of(ScalarType.FLOAT16, Fixture.X_SHAPE, new byte[2048]))))
                    .isEqualTo(NpuException.Code.TYPE_MISMATCH);
            assertThat(codeOf(() -> session.setInput("nope", Fixture.x())))
                    .isEqualTo(NpuException.Code.NOT_FOUND);
            assertThat(codeOf(session::submit)).isEqualTo(NpuException.Code.STATE);
        }
    }

    @Test
    void rejectsUnknownFunctionsAndOutputs() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            assertThat(codeOf(() -> model.openSession("nope"))).isEqualTo(NpuException.Code.NOT_FOUND);
            try (NpuSession session = model.openSession("main")) {
                assertThat(codeOf(() -> session.output("y"))).isEqualTo(NpuException.Code.NOT_FOUND);
                session.run(Map.of("x", Fixture.x()));
                assertThat(codeOf(() -> session.output("nope"))).isEqualTo(NpuException.Code.NOT_FOUND);
            }
        }
    }

    @Test
    void awaitWithoutSubmitIsAStateError() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            assertThat(codeOf(session::await)).isEqualTo(NpuException.Code.STATE);
        }
    }

    @Test
    void recoversAfterErrors() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            codeOf(() -> session.setInput("x", Tensor.of(ScalarType.INT32, Fixture.X_SHAPE, new byte[4096])));
            codeOf(session::submit);
            Map<String, Tensor> out = session.run(Map.of("x", Fixture.x()));
            assertThat(out.get("top").toIntArray()).containsExactly(Fixture.topReference());
        }
    }
}
