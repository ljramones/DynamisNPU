package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportProofTest.binding;
import static org.dynamisengine.npu.TransportProofTest.spec;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * N2 carryover 1, binding rules: the same accepted and rejected requests at the Java boundary
 * ({@link NpuSession#setInput(String, TensorView)}, and {@link NpuSession#run} for byte counts) and
 * at the native boundary (a raw dnpu_session_set_input with the same name, type, shape and byte
 * count). Both must give the same outcome. Where Java can decide, it refuses before the downcall;
 * where only the provider knows (an interleaved layout), Java passes the request through and the
 * bridge refuses it. The layout rules have their own shared table (LayoutRuleConsistencyTest).
 */
@Tag("test-hooks")
class BindingConsistencyTest {

    static final long[] SHAPE = {2, 3};
    static final String EXTRA = spec(
            List.of(binding("x", ScalarType.FLOAT32, SHAPE, null, null),
                    "{\"name\":\"u\",\"type\":-1,\"shape\":[2,3]}",
                    "{\"name\":\"v\",\"type\":1,\"shape\":[2,4],\"interleave\":[1,2]}",
                    binding("d", ScalarType.FLOAT32, new long[] {-1, -1}, null, null)),
            List.of(binding("y", ScalarType.FLOAT32, SHAPE, null, "x")));
    static final String X_ONLY = spec(List.of(binding("x", ScalarType.FLOAT32, SHAPE, null, null)),
            List.of(binding("y", ScalarType.FLOAT32, SHAPE, null, "x")));
    static final List<String> EVIDENCE = new ArrayList<>();

    /** One request. {@code byteDelta} makes the byte count disagree with the shape; {@code layer}: who must refuse. */
    record Case(String id, String spec, String name, ScalarType type, long[] shape, long byteDelta, String expected,
                String layer) {
        @Override
        public String toString() {
            return id;
        }
    }

    static Stream<Case> cases() {
        long big = 1L << 40;
        long half = 1L << 31;
        return Stream.of(
                new Case("static input, exact", EXTRA, "x", ScalarType.FLOAT32, SHAPE, 0, "OK", "accepted"),
                new Case("dynamic input [5,7]", EXTRA, "d", ScalarType.FLOAT32, new long[] {5, 7}, 0, "OK", "accepted"),
                new Case("dynamic input [1,1]", EXTRA, "d", ScalarType.FLOAT32, new long[] {1, 1}, 0, "OK", "accepted"),
                new Case("type mismatch", EXTRA, "x", ScalarType.INT32, SHAPE, 0, "TYPE_MISMATCH", "Java"),
                new Case("rank mismatch", EXTRA, "x", ScalarType.FLOAT32, new long[] {6}, 0, "SHAPE_MISMATCH", "Java"),
                new Case("rank above 8", EXTRA, "x", ScalarType.FLOAT32, new long[] {1, 1, 1, 1, 1, 1, 1, 1, 6}, 0,
                        "SHAPE_MISMATCH", "Java"),
                new Case("static dimension mismatch", EXTRA, "x", ScalarType.FLOAT32, new long[] {3, 2}, 0,
                        "SHAPE_MISMATCH", "Java"),
                new Case("zero dimension", EXTRA, "x", ScalarType.FLOAT32, new long[] {2, 0}, 0, "SHAPE_MISMATCH", "Java"),
                new Case("negative dimension", EXTRA, "x", ScalarType.FLOAT32, new long[] {2, -3}, 0, "SHAPE_MISMATCH",
                        "Java"),
                new Case("dynamic zero dimension", EXTRA, "d", ScalarType.FLOAT32, new long[] {0, 4}, 0,
                        "SHAPE_MISMATCH", "Java"),
                new Case("dynamic rank mismatch", EXTRA, "d", ScalarType.FLOAT32, new long[] {5}, 0, "SHAPE_MISMATCH",
                        "Java"),
                new Case("element count overflow", EXTRA, "d", ScalarType.FLOAT32, new long[] {big, big}, 0,
                        "INVALID_ARGUMENT", "Java"),
                new Case("byte count overflow", EXTRA, "d", ScalarType.FLOAT32, new long[] {half, half}, 0,
                        "INVALID_ARGUMENT", "Java"),
                new Case("unknown name", EXTRA, "nope", ScalarType.FLOAT32, SHAPE, 0, "NOT_FOUND", "Java"),
                new Case("declared type ABI 2 cannot transfer", EXTRA, "u", ScalarType.FLOAT32, SHAPE, 0, "UNSUPPORTED",
                        "Java"),
                new Case("interleaved provider layout", EXTRA, "v", ScalarType.FLOAT32, new long[] {2, 4}, 0,
                        "UNSUPPORTED", "native"),
                new Case("short byte count", X_ONLY, "x", ScalarType.FLOAT32, SHAPE, -4, "INVALID_ARGUMENT", "Java"),
                new Case("long byte count", X_ONLY, "x", ScalarType.FLOAT32, SHAPE, 4, "INVALID_ARGUMENT", "Java"));
    }

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
        assertThat(NpuRuntime.libraryIdentity().features() & NativeBridge.FEATURE_TEST_HOOKS)
                .as("this class needs the test-hook library").isNotZero();
    }

    @AfterEach
    void nothingLeaks() {
        assertThat(TestHooks.census()).as("{live handles, leases}").containsExactly(0, 0);
    }

    @AfterAll
    static void writeEvidence() {
        List<String> lines = new ArrayList<>();
        lines.add("# case\texpected\tJava boundary\tnative boundary\tJava downcalls\trefusing side");
        synchronized (EVIDENCE) {
            lines.addAll(EVIDENCE);
        }
        TransportFixtures.evidence("n2-carryover1-binding-consistency.tsv", lines);
    }

    static long dense(Case c) {
        try {
            long n = c.type().byteSize();
            for (long d : c.shape()) {
                n = Math.multiplyExact(n, d);
            }
            return n < 0 ? 0 : n;
        } catch (ArithmeticException e) {
            return 24;
        }
    }

    static String javaBoundary(Case c, NpuSession session, Arena arena) {
        try {
            if (c.byteDelta() != 0) {
                // A tensor whose bytes disagree with its shape (package-private adopt), through run's validation.
                Tensor wrong = Tensor.adopt(c.type(), c.shape(), new byte[(int) (dense(c) + c.byteDelta())]);
                session.run(Map.of(c.name(), wrong));
            } else {
                long bytes = dense(c);
                MemorySegment s = arena.allocate(Math.max(1, Math.min(bytes, 1 << 20)), 16);
                TensorView view = TensorView.of(s, c.type(), c.shape(), TensorView.rowMajorByteStrides(c.type(),
                        positive(c.shape())), 0);
                session.setInput(c.name(), view);
            }
            return "OK";
        } catch (NpuException e) {
            return e.code().name();
        }
    }

    /** Row-major strides need non-negative extents; a negative dimension is still passed to TensorView as given. */
    private static long[] positive(long[] shape) {
        long[] p = shape.clone();
        for (int i = 0; i < p.length; i++) {
            p[i] = Math.max(p[i], 1);
        }
        return p;
    }

    static String nativeBoundary(Case c, NpuSession session) {
        int status = TestHooks.guardOf(session).call(handle -> {
            try (Arena a = Arena.ofConfined()) {
                MemorySegment dims = a.allocate(JAVA_LONG, Math.max(1, c.shape().length));
                for (int i = 0; i < c.shape().length; i++) {
                    dims.setAtIndex(JAVA_LONG, i, c.shape()[i]);
                }
                long count = dense(c) + c.byteDelta();
                MemorySegment data = a.allocate(Math.max(1, Math.min(count, 1 << 20)) + 8, 16);
                return NativeBridge.get().sessionSetInput(handle, a.allocateFrom(c.name()), c.type().code(),
                        c.shape().length, dims, data, count);
            }
        });
        return status == 0 ? "OK" : NpuException.Code.fromStatus(status).name();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    void bothBoundariesGiveTheSameOutcome(Case c) {
        String java;
        String nat;
        long javaCalls;
        try (Arena arena = Arena.ofConfined()) {
            try (NpuModel model = TestHooks.transportModel(c.spec()); NpuSession session = model.openSession("main")) {
                long before = NativeBridge.get().transferCalls()[0];
                java = javaBoundary(c, session, arena);
                javaCalls = NativeBridge.get().transferCalls()[0] - before;
            }
            try (NpuModel model = TestHooks.transportModel(c.spec()); NpuSession session = model.openSession("main")) {
                nat = nativeBoundary(c, session);
            }
        }
        String side = javaCalls == 0 ? "Java" : (java.equals("OK") ? "accepted" : "native");
        synchronized (EVIDENCE) {
            EVIDENCE.add(String.join("\t", c.id(), c.expected(), java, nat, Long.toString(javaCalls), side));
        }
        assertThat(java).as(c.id() + " at the Java boundary").isEqualTo(c.expected());
        assertThat(nat).as(c.id() + " at the native boundary").isEqualTo(c.expected());
        assertThat(side).as(c.id() + ": the side that decides").isEqualTo(c.layer());
    }
}
