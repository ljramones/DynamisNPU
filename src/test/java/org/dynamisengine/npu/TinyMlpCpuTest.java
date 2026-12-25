package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * N0 step 2, CPU control arm: one verified Java call of the tiny-mlp fixture, compared with
 * the independent native Swift caller under the same model, inputs, specialization and
 * precision.
 *
 * <p>Declared tolerance: Java and native outputs must be bitwise identical. Both routes run
 * the same Core AI specialization on identical input bytes, so any difference is a bridge
 * defect. The float64 reference is a sanity bound only (max abs 1e-4).
 */
@Tag("model-call")
class TinyMlpCpuTest {

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
    }

    @Test
    void describesTypedInputsAndOutputs() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            assertThat(model.functionNames()).containsExactly("main");
            FunctionSignature main = model.signature("main");
            assertThat(main.inputs()).containsExactly(
                    new TensorSpec("x", ScalarType.FLOAT32, List.of(1L, 16L, 64L)));
            assertThat(main.outputs()).containsExactlyInAnyOrder(
                    new TensorSpec("y", ScalarType.FLOAT32, List.of(1L, 16L, 32L)),
                    new TensorSpec("top", ScalarType.INT32, List.of(1L, 16L, 1L)));
            assertThat(main.states()).isEmpty();
        }
    }

    @Test
    void javaRouteMatchesTheFloat64ReferenceWithinSanityBound() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            Map<String, Tensor> out = session.run(Map.of("x", Fixture.x()));
            float[] y = out.get("y").toFloatArray();
            double[] reference = Fixture.yReference();
            double worst = 0;
            for (int i = 0; i < y.length; i++) {
                worst = Math.max(worst, Math.abs(y[i] - reference[i]));
            }
            assertThat(worst).isLessThan(1e-4);
            assertThat(out.get("top").shape()).containsExactly(Fixture.TOP_SHAPE);
            assertThat(out.get("top").toIntArray()).containsExactly(Fixture.topReference());
        }
    }

    @Test
    void javaRouteIsBitwiseIdenticalToTheNativeSwiftCaller(@TempDir Path tmp) throws Exception {
        Path nativeOut = Fixture.runNativeComparator(ComputePolicy.CPU_ONLY, tmp.resolve("native"));
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            Map<String, Tensor> out = session.run(Map.of("x", Fixture.x()));
            assertThat(out.get("y").bytes()).isEqualTo(Files.readAllBytes(nativeOut.resolve("y.bin")));
            assertThat(out.get("top").bytes()).isEqualTo(Files.readAllBytes(nativeOut.resolve("top.bin")));
        }
    }

    @Test
    void reportsLayoutCopiesAndOwnership() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            session.run(Map.of("x", Fixture.x()));
            Map<String, Object> report = Json.parseObject(session.reportJson());
            assertThat(report).containsEntry("completed_runs", 1L).containsEntry("failed_runs", 0L);
            @SuppressWarnings("unchecked")
            Map<String, Map<String, Object>> inputs = (Map<String, Map<String, Object>>) report.get("inputs");
            assertThat(inputs.get("x")).containsEntry("bytes", 4096L).containsEntry("copies", 1L)
                    .containsKey("native_strides_elements");
            @SuppressWarnings("unchecked")
            Map<String, Map<String, Object>> outputs = (Map<String, Map<String, Object>>) report.get("outputs");
            assertThat(outputs.get("y")).containsEntry("bytes", 2048L).containsEntry("copies", 1L);
            assertThat(report).containsKey("ownership");
        }
    }

    @Test
    void placementSeparatesRequestFromObservation() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            PlacementRecord placement = model.placement();
            assertThat(placement.requestedPolicy()).isEqualTo("cpu-only");
            assertThat(placement.enforcedRestriction()).isEqualTo("cpu-only");
            assertThat(placement.fallbackPermitted()).isFalse();
            assertThat(placement.permittedUnits()).containsExactly("cpu");
            assertThat(placement.availableComputeUnits()).contains("cpu");
            assertThat(placement.specializationSource()).isIn("cache", "specialized");
            assertThat(placement.plannedPlacement()).isEqualTo("unknown");
            assertThat(placement.observedPlacement()).isEqualTo("unknown");
            assertThat(placement.evidenceSource()).isEqualTo("none");
            assertThat(placement.unknowns()).isNotEmpty();
            assertThat(Json.parseObject(placement.toJson())).containsEntry("requested_policy", "cpu-only");
        }
    }

    /**
     * N1 session corrections, finding B, live: after a complete run, a request that omits x is
     * rejected with a typed error and submits nothing (the session's run counters and result
     * serial do not move), and a later complete run with a distinct x returns exactly what a
     * fresh session returns for that x.
     */
    @Test
    void anIncompleteRequestIsRejectedWithoutSubmittingAndTheSessionRecovers() {
        Tensor x1 = Fixture.x();
        Tensor x2 = tokensReversed(x1);
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            Map<String, Tensor> freshX2;
            try (NpuSession fresh = model.openSession("main")) {
                freshX2 = fresh.run(Map.of("x", x2));
            }
            try (NpuSession session = model.openSession("main")) {
                Map<String, Tensor> first = session.run(Map.of("x", x1));
                assertThat(first.get("y").bytes()).as("x1 and x2 give distinguishable results")
                        .isNotEqualTo(freshX2.get("y").bytes());
                Map<String, Object> before = Json.parseObject(session.reportJson());
                NpuException.Code rejected = null;
                try {
                    session.run(Map.of());
                } catch (NpuException e) {
                    rejected = e.code();
                }
                assertThat(rejected).as("a request without x").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
                Map<String, Object> after = Json.parseObject(session.reportJson());
                for (String key : List.of("result_serial", "completed_runs", "failed_runs")) {
                    assertThat(after.get(key)).as("%s: nothing was submitted", key).isEqualTo(before.get(key));
                }
                Map<String, Tensor> last = session.run(Map.of("x", x2));
                assertThat(last.get("y").bytes()).as("y matches a fresh session's").isEqualTo(freshX2.get("y").bytes());
                assertThat(last.get("top").bytes()).as("top matches a fresh session's").isEqualTo(freshX2.get("top").bytes());
                assertThat(Json.parseObject(session.reportJson())).containsEntry("completed_runs", 2L)
                        .containsEntry("result_serial", 2L);
            }
        }
    }

    /** The fixture input with its 16 tokens in reverse order. */
    private static Tensor tokensReversed(Tensor x) {
        float[] in = x.toFloatArray();
        float[] out = new float[in.length];
        int width = (int) Fixture.X_SHAPE[2];
        int tokens = (int) Fixture.X_SHAPE[1];
        for (int t = 0; t < tokens; t++) {
            System.arraycopy(in, (tokens - 1 - t) * width, out, t * width, width);
        }
        return Tensor.ofFloat32(Fixture.X_SHAPE, out);
    }

    @Test
    void secondLoadReusesTheCachedSpecialization() {
        try (NpuModel first = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            assertThat(first.placement().specializationSource()).isIn("cache", "specialized");
        }
        try (NpuModel second = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            assertThat(second.placement().specializationSource()).isEqualTo("cache");
        }
    }
}
