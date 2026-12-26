package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Path;
import org.junit.jupiter.api.Test;

/**
 * Policy semantics, checked without the native bridge: only cpu-only is an enforced
 * restriction, a preference permits fallback, and a restriction Core AI cannot enforce is
 * refused before anything is loaded, never weakened to a preference.
 */
class PolicyTest {

    @Test
    void onlyCpuOnlyIsAnEnforcedRestriction() {
        assertThat(ComputePolicy.CPU_ONLY.isEnforceable()).isTrue();
        assertThat(ComputePolicy.CPU_ONLY.permitsFallback()).isFalse();
        for (ComputePolicy p : new ComputePolicy[] {ComputePolicy.DEFAULT, ComputePolicy.PREFER_CPU,
                ComputePolicy.PREFER_GPU, ComputePolicy.PREFER_NEURAL_ENGINE}) {
            assertThat(p.isEnforceable()).as(p.id()).isTrue();
            assertThat(p.permitsFallback()).as(p.id()).isTrue();
        }
        assertThat(ComputePolicy.EXCLUDE_GPU.isEnforceable()).isFalse();
        assertThat(ComputePolicy.REQUIRE_NEURAL_ENGINE.isEnforceable()).isFalse();
    }

    @Test
    void unenforceableRestrictionsAreRefusedBeforeTheAssetOrBridge() {
        Path absent = Path.of("/nonexistent/never-read.aimodel");
        for (ComputePolicy p : new ComputePolicy[] {ComputePolicy.EXCLUDE_GPU, ComputePolicy.REQUIRE_NEURAL_ENGINE}) {
            assertThatThrownBy(() -> NpuRuntime.load(absent, p))
                    .isInstanceOfSatisfying(NpuException.class, e -> {
                        assertThat(e.code()).isEqualTo(NpuException.Code.POLICY_REFUSED);
                        assertThat(e.getMessage()).contains(p.id()).contains("cpu-only");
                    });
        }
    }

    @Test
    void idsRoundTrip() {
        for (ComputePolicy p : ComputePolicy.values()) {
            assertThat(ComputePolicy.fromId(p.id())).isEqualTo(p);
        }
        assertThatThrownBy(() -> ComputePolicy.fromId("no-gpu")).isInstanceOf(IllegalArgumentException.class);
    }
}
