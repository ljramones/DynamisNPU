package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Map;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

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
    void errorTextIsEmptyAfterASuccessfulCall() {
        NpuRuntime.runtimeInfoJson();
        assertThat(NativeBridge.get().lastError()).isEmpty();
    }
}
