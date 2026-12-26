package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * The production bridge's non-inference entry points: version, negotiated features, identity,
 * runtime facts and the policy table. Loads no model.
 */
class NativeBridgeTest {

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
    }

    @Test
    void abiMatchesTheJavaRuntime() {
        assertThat(NpuRuntime.abiVersion()).isEqualTo(NativeBridge.ABI);
    }

    @Test
    void runtimeInfoReportsAvailabilityNotPlacement() {
        Map<String, Object> info = Json.parseObject(NpuRuntime.runtimeInfoJson());
        assertThat(info).containsKeys("os_version", "device_architecture_name", "available_compute_unit_kinds");
        assertThat(info.get("available_compute_unit_kinds").toString()).contains("cpu");
        assertThat(info).doesNotContainKey("placement");
    }

    @Test
    void identityIsTheFileThatWasOpenedAndDigested() throws Exception {
        BridgeIdentity id = NpuRuntime.libraryIdentity();
        assertThat(id.abi()).isEqualTo(2);
        assertThat(id.features() & NativeBridge.REQUIRED_FEATURES).isEqualTo(NativeBridge.REQUIRED_FEATURES);
        assertThat(id.features() & NativeBridge.FEATURE_TEST_HOOKS).as("production build").isZero();
        assertThat(id.featureNames()).contains("status-on-every-call", "generation-handles", "call-leases",
                "policy-refusal", "checked-layout", "library-identity");
        assertThat(id.sha256()).isEqualTo(NativeBridge.sha256(id.path()));
        Map<String, Object> info = Json.parseObject(NpuRuntime.runtimeInfoJson());
        assertThat(Path.of((String) info.get("library_path")).toRealPath()).isEqualTo(id.path());
        assertThat(NpuRuntime.libraryPath()).isEqualTo(id.path());
    }

    @Test
    void runtimeInfoPublishesThePolicyTable() {
        @SuppressWarnings("unchecked")
        Map<String, Object> policies = (Map<String, Object>) Json.parseObject(NpuRuntime.runtimeInfoJson()).get("policies");
        assertThat(policies.get("enforceable_restrictions")).isEqualTo(List.of("cpu-only"));
        assertThat(policies.get("refused").toString()).contains("exclude-gpu", "require-neural-engine");
    }

    @Test
    void errorTextIsEmptyAfterASuccessfulCall() {
        NpuRuntime.runtimeInfoJson();
        assertThat(NativeBridge.get().lastError()).isEmpty();
    }
}
