package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

/** Unsupported OS is distinguished from an unavailable bridge (F11), with nothing native touched. */
class PlatformCheckTest {

    private static NpuException.Code codeOf(String os, String arch, String version) {
        try {
            NativeBridge.checkPlatform(os, arch, version);
            return NpuException.Code.OK;
        } catch (NpuException e) {
            return e.code();
        }
    }

    @Test
    void acceptsMacOs27OrLaterOnArm64() {
        assertThatCode(() -> NativeBridge.checkPlatform("Mac OS X", "aarch64", "27.0.1")).doesNotThrowAnyException();
        assertThatCode(() -> NativeBridge.checkPlatform("Mac OS X", "aarch64", "28.0")).doesNotThrowAnyException();
    }

    @Test
    void refusesOtherPlatformsAsUnsupported() {
        assertThat(codeOf("Linux", "aarch64", "6.8.0")).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThat(codeOf("Windows 11", "amd64", "10.0")).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThat(codeOf("Mac OS X", "x86_64", "27.0")).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThat(codeOf("Mac OS X", "aarch64", "26.4")).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThat(codeOf("Mac OS X", "aarch64", "15.6")).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThat(codeOf("Mac OS X", "aarch64", "garbage")).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThat(codeOf(null, null, null)).isEqualTo(NpuException.Code.UNSUPPORTED_PLATFORM);
        assertThatThrownBy(() -> NativeBridge.checkPlatform("Mac OS X", "aarch64", "26.4"))
                .hasMessageContaining("macOS 27 or later");
    }

    @Test
    void parsesMajorVersions() {
        assertThat(NativeBridge.majorVersion("27.0.1")).isEqualTo(27);
        assertThat(NativeBridge.majorVersion("27")).isEqualTo(27);
        assertThat(NativeBridge.majorVersion("")).isEqualTo(-1);
        assertThat(NativeBridge.majorVersion("x27")).isEqualTo(-1);
        assertThat(NativeBridge.majorVersion("99999999999999.0")).isEqualTo(-1);
    }
}
