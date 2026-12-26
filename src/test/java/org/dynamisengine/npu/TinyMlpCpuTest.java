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
