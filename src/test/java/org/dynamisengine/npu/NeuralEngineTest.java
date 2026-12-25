package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

/**
 * N0 step 3, Neural Engine arm. Disabled unless {@code -Ddynamisnpu.neural-engine=true}, which
 * is to be set only under the shared CPU/GPU lock and the full host procedure.
 *
 * <p>Passing establishes bridge agreement under a Neural Engine preference. It does not
 * establish placement: {@link PlacementRecord#observedPlacement()} stays "unknown", and a
 * preference permits fallback to any available unit.
 */
@Tag("model-call")
@EnabledIfSystemProperty(named = "dynamisnpu.neural-engine", matches = "true")
class NeuralEngineTest {

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
    }

    @Test
    void preferNeuralEngineAgreesWithTheNativeCaller(@TempDir Path tmp) throws Exception {
        Path nativeOut = Fixture.runNativeComparator(ComputePolicy.PREFER_NEURAL_ENGINE, tmp.resolve("native"));
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.PREFER_NEURAL_ENGINE);
             NpuSession session = model.openSession("main")) {
            PlacementRecord placement = model.placement();
            assertThat(placement.preferredUnit()).isEqualTo("neuralEngine");
            assertThat(placement.fallbackPermitted()).isTrue();
            assertThat(placement.enforcedRestriction()).isEqualTo("none");
            assertThat(placement.observedPlacement()).isEqualTo("unknown");
            Map<String, Tensor> out = session.run(Map.of("x", Fixture.x()));
            assertThat(out.get("y").bytes()).isEqualTo(Files.readAllBytes(nativeOut.resolve("y.bin")));
            assertThat(out.get("top").bytes()).isEqualTo(Files.readAllBytes(nativeOut.resolve("top.bin")));
        }
    }
}
