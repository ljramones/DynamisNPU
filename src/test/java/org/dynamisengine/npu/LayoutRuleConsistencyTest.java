package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.MemorySegment;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * N2 carryover 1: the Java side of the shared layout-rule table (src/test/resources/n2/layout-cases.tsv).
 * The native bridge_selftest runs the same rows through Layout.plan and Layout.requireFits. Each row
 * names the expected outcome at both boundaries; they must agree on acceptance, and differ in code
 * only where the table says why (a malformed caller view is INVALID_ARGUMENT, a provider layout the
 * bridge cannot use is UNSUPPORTED). Pure Java: no native library is needed, and no memory is touched.
 */
class LayoutRuleConsistencyTest {

    record Row(String id, long[] shape, long[] elementStrides, int width, long byteOffset, boolean write, String storage,
               String java, String nativeOutcome) {
        @Override
        public String toString() {
            return id + " (" + (write ? "write" : "read") + ")";
        }
    }

    static List<Row> rows() throws IOException {
        List<Row> rows = new ArrayList<>();
        try (InputStream in = LayoutRuleConsistencyTest.class.getResourceAsStream("/n2/layout-cases.tsv")) {
            assertThat(in).as("the shared layout case table is on the test class path").isNotNull();
            for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
                if (line.isBlank() || line.startsWith("#")) {
                    continue;
                }
                String[] f = line.split("\t", -1);
                assertThat(f).as(line).hasSize(9);
                rows.add(new Row(f[0], longs(f[1]), longs(f[2]), Integer.parseInt(f[3]), Long.parseLong(f[4]),
                        f[5].equals("write"), f[6], f[7], f[8]));
            }
        }
        return rows;
    }

    static Stream<Row> cases() throws IOException {
        return rows().stream();
    }

    private static long[] longs(String field) {
        return field.equals("-") ? new long[0] : Arrays.stream(field.split(",")).mapToLong(Long::parseLong).toArray();
    }

    static ScalarType typeOfWidth(int width) {
        return switch (width) {
            case 1 -> ScalarType.UINT8;
            case 2 -> ScalarType.INT16;
            case 4 -> ScalarType.FLOAT32;
            case 8 -> ScalarType.INT64;
            default -> throw new IllegalArgumentException("width " + width);
        };
    }

    /** The extent by exact (BigInteger) arithmetic, independent of TensorView; null when it does not apply. */
    static BigInteger extent(Row r) {
        if (r.shape().length != r.elementStrides().length || Arrays.stream(r.shape()).anyMatch(d -> d <= 0)) {
            return BigInteger.ZERO;
        }
        BigInteger e = BigInteger.valueOf(r.byteOffset()).add(BigInteger.valueOf(r.width()));
        for (int d = 0; d < r.shape().length; d++) {
            if (r.shape()[d] > 1) {
                e = e.add(BigInteger.valueOf(r.shape()[d] - 1).multiply(BigInteger.valueOf(r.elementStrides()[d]))
                        .multiply(BigInteger.valueOf(r.width())));
            }
        }
        return e;
    }

    static long storageBytes(Row r) {
        BigInteger extent = extent(r);
        boolean fits = extent.bitLength() < 63;
        return switch (r.storage()) {
            case "extent" -> fits ? extent.longValueExact() : 64;
            case "short" -> fits ? extent.longValueExact() - 1 : 64;
            default -> Long.parseLong(r.storage());
        };
    }

    /** What the Java boundary does with the row: OK or the typed code. */
    @SuppressWarnings("restricted")
    static String javaOutcome(Row r) {
        try {
            long[] byteStrides = new long[r.elementStrides().length];
            for (int d = 0; d < byteStrides.length; d++) {
                // The caller's conversion, with the same checked arithmetic.
                byteStrides[d] = TensorView.multiply(r.elementStrides()[d], r.width(), "byte stride");
            }
            // A segment of the row's size that is never dereferenced: only validation runs.
            MemorySegment storage = MemorySegment.NULL.reinterpret(storageBytes(r));
            TensorView view = TensorView.of(storage, typeOfWidth(r.width()), r.shape(), byteStrides, r.byteOffset());
            if (r.write()) {
                view.requireWritable();
            } else {
                view.requireReadable();
            }
            return "OK";
        } catch (NpuException e) {
            return e.code().name();
        }
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void javaBoundaryGivesTheTabledOutcome(Row r) {
        assertThat(javaOutcome(r)).as(r.id()).isEqualTo(r.java());
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void bothBoundariesAgreeOnAcceptance(Row r) {
        assertThat(r.java().equals("OK")).as(r.id() + ": the table must accept or reject at both boundaries alike")
                .isEqualTo(r.nativeOutcome().equals("OK"));
        if (!r.java().equals(r.nativeOutcome())) {
            // The only permitted difference: caller-malformed (Java) versus provider-unsupported (native).
            assertThat(r.java() + "/" + r.nativeOutcome()).as(r.id()).isEqualTo("INVALID_ARGUMENT/UNSUPPORTED");
        }
    }

    @Test
    void theTableCoversEveryRuleAndBothUses() throws IOException {
        List<Row> rows = rows();
        assertThat(rows).hasSizeGreaterThanOrEqualTo(30);
        assertThat(rows.stream().filter(Row::write).count()).isGreaterThanOrEqualTo(10);
        assertThat(rows.stream().filter(r -> !r.write()).count()).isGreaterThanOrEqualTo(10);
        assertThat(rows.stream().map(Row::java).distinct()).contains("OK", "INVALID_ARGUMENT", "SHAPE_MISMATCH");
        assertThat(rows.stream().map(Row::nativeOutcome).distinct())
                .contains("OK", "INVALID_ARGUMENT", "UNSUPPORTED", "SHAPE_MISMATCH");
        assertThat(rows.stream().filter(r -> r.id().startsWith("overflow-")).count()).isGreaterThanOrEqualTo(6);
    }
}
