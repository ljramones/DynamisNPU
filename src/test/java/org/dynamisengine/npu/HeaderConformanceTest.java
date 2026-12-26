package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * The Java constants agree with native/include/dynamis_npu.h, number for number: status codes
 * (so codes map by number alone, F3), compute policies, scalar types, value kinds, feature bits
 * and the ABI version. Reads the header; needs no native library.
 */
class HeaderConformanceTest {

    private static final Map<String, Long> HEADER = new HashMap<>();

    @BeforeAll
    static void readHeader() throws IOException {
        Path header = Path.of("native/include/dynamis_npu.h");
        assumeTrue(Files.isRegularFile(header), "header not found from " + Path.of("").toAbsolutePath());
        String text = Files.readString(header);
        Matcher enums = Pattern.compile("\\b(DNPU_[A-Z0-9_]+)\\s*=\\s*(\\d+)").matcher(text);
        while (enums.find()) {
            HEADER.put(enums.group(1), Long.parseLong(enums.group(2)));
        }
        Matcher shifts = Pattern.compile("#define\\s+(DNPU_FEATURE_[A-Z_]+)\\s+\\(1ull\\s*<<\\s*(\\d+)\\)").matcher(text);
        while (shifts.find()) {
            HEADER.put(shifts.group(1), 1L << Integer.parseInt(shifts.group(2)));
        }
        Matcher abi = Pattern.compile("#define\\s+DNPU_ABI_VERSION\\s+(\\d+)u").matcher(text);
        assertThat(abi.find()).isTrue();
        HEADER.put("DNPU_ABI_VERSION", Long.parseLong(abi.group(1)));
        Matcher rank = Pattern.compile("#define\\s+DNPU_MAX_RANK\\s+(\\d+)").matcher(text);
        assertThat(rank.find()).isTrue();
        HEADER.put("DNPU_MAX_RANK", Long.parseLong(rank.group(1)));
    }

    @Test
    void abiAndRank() {
        assertThat(HEADER.get("DNPU_ABI_VERSION")).isEqualTo(NativeBridge.ABI);
        assertThat(HEADER.get("DNPU_MAX_RANK")).isEqualTo(NativeBridge.MAX_RANK);
    }

    @Test
    void everyNativeStatusHasTheSameJavaCode() {
        int nativeCodes = 0;
        for (NpuException.Code code : NpuException.Code.values()) {
            if (code.status() < 0) {
                continue;
            }
            String name = code == NpuException.Code.OK ? "DNPU_OK" : "DNPU_ERR_" + code.name();
            assertThat(HEADER).as(name).containsEntry(name, (long) code.status());
            assertThat(NpuException.Code.fromStatus(code.status())).isEqualTo(code);
            nativeCodes++;
        }
        long headerCodes = HEADER.keySet().stream().filter(k -> k.equals("DNPU_OK") || k.startsWith("DNPU_ERR_")).count();
        assertThat(nativeCodes).isEqualTo(headerCodes);
        assertThat(NpuException.Code.fromStatus(99)).isEqualTo(NpuException.Code.UNKNOWN);
        assertThat(NpuException.Code.fromStatus(-1)).isEqualTo(NpuException.Code.UNKNOWN);
    }

    @Test
    void policiesScalarsKindsAndFeatures() {
        for (ComputePolicy policy : ComputePolicy.values()) {
            assertThat(HEADER).containsEntry("DNPU_COMPUTE_" + policy.name(), (long) policy.code());
        }
        assertThat(HEADER.keySet().stream().filter(k -> k.startsWith("DNPU_COMPUTE_")).count())
                .isEqualTo(ComputePolicy.values().length);
        for (ScalarType type : ScalarType.values()) {
            assertThat(HEADER).containsEntry("DNPU_SCALAR_" + type.name(), (long) type.code());
        }
        assertThat(HEADER).containsEntry("DNPU_VALUE_INPUT", (long) NativeBridge.VALUE_INPUT)
                .containsEntry("DNPU_VALUE_OUTPUT", (long) NativeBridge.VALUE_OUTPUT)
                .containsEntry("DNPU_VALUE_STATE", (long) NativeBridge.VALUE_STATE);
        assertThat(HEADER).containsEntry("DNPU_FEATURE_STATUS_ON_EVERY_CALL", NativeBridge.FEATURE_STATUS_ON_EVERY_CALL)
                .containsEntry("DNPU_FEATURE_GENERATION_HANDLES", NativeBridge.FEATURE_GENERATION_HANDLES)
                .containsEntry("DNPU_FEATURE_CALL_LEASES", NativeBridge.FEATURE_CALL_LEASES)
                .containsEntry("DNPU_FEATURE_POLICY_REFUSAL", NativeBridge.FEATURE_POLICY_REFUSAL)
                .containsEntry("DNPU_FEATURE_CHECKED_LAYOUT", NativeBridge.FEATURE_CHECKED_LAYOUT)
                .containsEntry("DNPU_FEATURE_LIBRARY_IDENTITY", NativeBridge.FEATURE_LIBRARY_IDENTITY)
                .containsEntry("DNPU_FEATURE_TEST_HOOKS", NativeBridge.FEATURE_TEST_HOOKS);
    }
}
