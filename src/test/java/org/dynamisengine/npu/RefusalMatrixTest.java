package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED;
import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportFixtures.coded;
import static org.dynamisengine.npu.TransportProofTest.binding;
import static org.dynamisengine.npu.TransportProofTest.spec;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicInteger;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N2.3: the refusal matrix. For each case: the earliest responsible layer, the expected and actual
 * typed error, evidence of the boundary reached (the transport model's native allocation and run
 * counters, the bridge's read counter), mutation checks (the previously installed input's native
 * bytes, the caller destination's sentinels), and recovery (the next valid operation succeeds).
 * Java-invalid storage is refused before any native call; native-only defects are refused by the
 * bridge before it allocates or writes. The rows are written to target/n2-evidence.
 */
@Tag("test-hooks")
class RefusalMatrixTest {

    static final long[] SHAPE = {2, 3};
    static final byte SENTINEL = (byte) 0x5A;
    static final int TAG_BEFORE = 0x3D;
    static final int TAG_AFTER = 0x3F;
    static final List<Row> ROWS = new ArrayList<>();
    static final long[] NONE = {0, 0};
    static final long[] DESCRIBED = {1, 0};
    static final long[] READ = {0, 1};
    static final long[] BOTH = {1, 1};

    /** x float32 [2,3] copied to y (native padded [4,1]); u (untransferable type), v (interleaved), d (dynamic). */
    static final String SPEC = spec(
            List.of(binding("x", ScalarType.FLOAT32, SHAPE, null, null)),
            List.of(binding("y", ScalarType.FLOAT32, SHAPE, new long[] {4, 1}, "x")));
    static final String SPEC_EXTRA = spec(
            List.of(binding("x", ScalarType.FLOAT32, SHAPE, null, null),
                    "{\"name\":\"u\",\"type\":-1,\"shape\":[2,3]}",
                    "{\"name\":\"v\",\"type\":1,\"shape\":[2,4],\"interleave\":[1,2]}",
                    binding("d", ScalarType.FLOAT32, new long[] {-1, -1}, null, null)),
            List.of(binding("y", ScalarType.FLOAT32, SHAPE, null, "x")));

    record Row(String id, String layer, String expected, String actual, String boundary, boolean unmutated,
               boolean recovered) {
        String line() {
            return String.join("\t", id, layer, expected, actual, boundary, unmutated ? "unchanged" : "MUTATED",
                    recovered ? "recovered" : "NOT RECOVERED");
        }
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
    static void writeMatrix() {
        List<String> lines = new ArrayList<>();
        lines.add("# case\tearliest layer\texpected\tactual\tboundary evidence\tprevious state\trecovery");
        synchronized (ROWS) {
            ROWS.forEach(r -> lines.add(r.line()));
        }
        TransportFixtures.evidence("n2-3-refusal-matrix.tsv", lines);
    }

    // ---- context ---------------------------------------------------------------------------------

    /** A transport model and session with x set to TAG_BEFORE values and, when established, one completed run. */
    static final class Ctx implements AutoCloseable {
        final NpuModel model;
        final NpuSession session;
        final Arena arena = Arena.ofConfined();
        final boolean ran;

        Ctx(String spec, boolean run) {
            model = TestHooks.transportModel(spec);
            session = model.openSession("main");
            session.setInput("x", view(TAG_BEFORE));
            if (run) {
                session.submit();
                session.await();
            }
            ran = run;
        }

        TensorView view(int tag) {
            byte[] dense = coded(ScalarType.FLOAT32, SHAPE, tag);
            MemorySegment s = arena.allocate(dense.length, 16);
            MemorySegment.copy(dense, 0, s, ValueLayout.JAVA_BYTE, 0, dense.length);
            return TensorView.rowMajor(s, ScalarType.FLOAT32, SHAPE);
        }

        long[] counters() {
            return TestHooks.transportCounters(model);
        }

        byte[] installed() {
            return TestHooks.inputStorage(session, "x").bytes();
        }

        long reads() {
            Object reads = Json.parseObject(session.reportJson()).get("output_reads");
            return ((Number) reads).longValue();
        }

        /** The next valid operation: set x, run, read y into a fresh view, compare. */
        boolean recover() {
            try {
                session.setInput("x", view(TAG_AFTER));
                if (!model.signature("main").inputs().stream().allMatch(s -> s.name().equals("x"))) {
                    // A model whose other inputs cannot be set: the next valid operation is this write.
                    TestHooks.InputStorage st = TestHooks.inputStorage(session, "x");
                    long[] offsets = TransportFixtures.referenceOffsets(SHAPE, TransportFixtures.times(st.elementStrides(), 4), 0);
                    return Arrays.equals(TransportFixtures.gathered(st.bytes(), 4, offsets),
                            coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER));
                }
                session.submit();
                session.await();
                MemorySegment out = arena.allocate(24, 16);
                session.readOutput("y", TensorView.rowMajor(out, ScalarType.FLOAT32, SHAPE));
                return Arrays.equals(out.toArray(ValueLayout.JAVA_BYTE), coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER));
            } catch (RuntimeException e) {
                return false;
            }
        }

        @Override
        public void close() {
            session.close();
            model.close();
            arena.close();
        }
    }

    @FunctionalInterface
    interface Act {
        void run(Ctx c) throws Throwable;
    }

    static String outcome(Act act, Ctx c) {
        try {
            act.run(c);
            return "OK";
        } catch (NpuException e) {
            return e.code().name();
        } catch (Throwable t) {
            return t.getClass().getSimpleName();
        }
    }

    static String status(int status) {
        return status == 0 ? "OK" : NpuException.Code.fromStatus(status).name();
    }

    /** A raw dnpu_session_set_input on the session's handle, bypassing every Java check. */
    static int rawSetInput(Ctx c, String name, int type, long[] shape, boolean misalignShape, boolean nullData,
                           long byteCount) {
        return TestHooks.guardOf(c.session).call(handle -> {
            try (Arena a = Arena.ofConfined()) {
                MemorySegment dims = a.allocate(8L * (shape.length + 1), 16);
                MemorySegment base = misalignShape ? dims.asSlice(1) : dims;
                for (int i = 0; i < shape.length; i++) {
                    base.set(JAVA_LONG_UNALIGNED, 8L * i, shape[i]);
                }
                MemorySegment data = nullData ? MemorySegment.NULL : a.allocate(Math.max(1, byteCount + 8), 16);
                return NativeBridge.get().sessionSetInput(handle, a.allocateFrom(name), type, shape.length, base, data,
                        byteCount);
            }
        });
    }

    // ---- input-side rows ----------------------------------------------------------------------------

    static void inputRow(String id, String layer, String expected, String spec, Act act) {
        try (Ctx c = new Ctx(spec, spec.equals(SPEC))) {
            long[] before = c.counters();
            byte[] installed = c.installed();
            long callsBefore = NativeBridge.get().transferCalls()[0];
            String actual = outcome(act, c);
            long calls = NativeBridge.get().transferCalls()[0] - callsBefore;
            long[] after = c.counters();
            boolean unmutated = Arrays.equals(installed, c.installed()) && after[1] == before[1];
            String boundary = "set_input downcalls +" + calls + ", native allocations " + before[0] + "->" + after[0]
                    + ", runs " + before[1] + "->" + after[1];
            Row row = new Row(id, layer, expected, actual, boundary, unmutated, c.recover());
            synchronized (ROWS) {
                ROWS.add(row);
            }
            assertThat(actual).as(row.line()).isEqualTo(expected);
            assertThat(after[0]).as(id + ": refused before any native allocation").isEqualTo(before[0]);
            assertThat(calls).as(id + ": the refusing side").isEqualTo(layer.startsWith("Java") ? 0 : 1);
            assertThat(unmutated).as(id + ": previous input and run count unchanged").isTrue();
            assertThat(row.recovered()).as(id + ": the next valid operation succeeds").isTrue();
        }
    }

    @Test
    void javaRefusesInvalidInputsBeforeAnyNativeCall() {
        String j = "Java (NpuSession/TensorView, before the downcall)";
        inputRow("type mismatch (int32 view for float32 x)", j, "TYPE_MISMATCH", SPEC,
                c -> c.session.setInput("x", TensorView.rowMajor(c.arena.allocate(24), ScalarType.INT32, SHAPE)));
        inputRow("rank mismatch ([6] for [2,3])", j, "SHAPE_MISMATCH", SPEC,
                c -> c.session.setInput("x", TensorView.rowMajor(c.arena.allocate(24), ScalarType.FLOAT32, 6)));
        inputRow("static dimension mismatch ([3,2] for [2,3])", j, "SHAPE_MISMATCH", SPEC,
                c -> c.session.setInput("x", TensorView.rowMajor(c.arena.allocate(24), ScalarType.FLOAT32, 3, 2)));
        inputRow("zero dimension ([2,0])", j, "SHAPE_MISMATCH", SPEC,
                c -> c.session.setInput("x", TensorView.of(c.arena.allocate(8), ScalarType.FLOAT32, new long[] {2, 0},
                        new long[] {4, 4}, 0)));
        inputRow("unknown binding name", j, "NOT_FOUND", SPEC,
                c -> c.session.setInput("nope", c.view(TAG_AFTER)));
        inputRow("short source (view beyond its 20-byte memory)", j, "INVALID_ARGUMENT", SPEC,
                c -> c.session.setInput("x", TensorView.rowMajor(c.arena.allocate(20), ScalarType.FLOAT32, SHAPE)));
        inputRow("overflowing source view", j, "INVALID_ARGUMENT", SPEC,
                c -> c.session.setInput("x", TensorView.of(c.arena.allocate(24), ScalarType.FLOAT32, SHAPE,
                        new long[] {Long.MAX_VALUE / 2 - 3, 4}, 0)));
        inputRow("misaligned source offset (2 for float32)", j, "INVALID_ARGUMENT", SPEC,
                c -> c.session.setInput("x", TensorView.of(c.arena.allocate(32), ScalarType.FLOAT32, SHAPE,
                        new long[] {12, 4}, 2)));
        // The deliberate stride-unit error on the Java side: row-major element strides [3, 1] for
        // float32 [2,3] passed where byte strides belong.
        inputRow("element strides given as byte strides ([3,1] for float32 [2,3])", j, "INVALID_ARGUMENT", SPEC,
                c -> c.session.setInput("x", TensorView.of(c.arena.allocate(24), ScalarType.FLOAT32, SHAPE,
                        new long[] {3, 1}, 0)));
        inputRow("negative source stride", j, "INVALID_ARGUMENT", SPEC,
                c -> c.session.setInput("x", TensorView.of(c.arena.allocate(32), ScalarType.FLOAT32, SHAPE,
                        new long[] {12, -4}, 8)));
        inputRow("closed caller arena", j, "INVALID_ARGUMENT", SPEC, c -> {
            Arena closed = Arena.ofConfined();
            TensorView late = TensorView.rowMajor(closed.allocate(24), ScalarType.FLOAT32, SHAPE);
            closed.close();
            c.session.setInput("x", late);
        });
        inputRow("caller memory confined to another thread", j, "INVALID_ARGUMENT", SPEC, c -> {
            TensorView mine = c.view(TAG_AFTER);
            try {
                CompletableFuture.runAsync(() -> c.session.setInput("x", mine)).join();
            } catch (java.util.concurrent.CompletionException e) {
                throw e.getCause();
            }
        });
        inputRow("declared type ABI 2 cannot transfer (u)", j, "UNSUPPORTED", SPEC_EXTRA,
                c -> c.session.setInput("u", c.view(TAG_AFTER)));
        // A valid broadcast read view (zero strides, 4 bytes of memory) whose dense size, and so its
        // staging, would be 8,590,196,736 bytes: above the profile's allocation bound.
        inputRow("transfer above the allocation bound (d: [65536, 32769] broadcast view)", j, "UNSUPPORTED", SPEC_EXTRA,
                c -> c.session.setInput("d", TensorView.of(c.arena.allocate(4), ScalarType.FLOAT32,
                        new long[] {65536, 32769}, new long[] {0, 0}, 0)));
    }

    @Test
    void theBridgeRefusesNativeOnlyDefectsBeforeItAllocatesOrWrites() {
        String n = "native (dnpu_session_set_input, before allocation)";
        int f32 = ScalarType.FLOAT32.code();
        inputRow("interleaved input storage (v), through the Java API", n, "UNSUPPORTED", SPEC_EXTRA,
                c -> c.session.setInput("v", TensorView.rowMajor(c.arena.allocate(32), ScalarType.FLOAT32, 2, 4)));
        inputRow("short source byte count (20 for 24)", n, "INVALID_ARGUMENT", SPEC,
                c -> check(rawSetInput(c, "x", f32, SHAPE, false, false, 20)));
        inputRow("long source byte count (28 for 24)", n, "INVALID_ARGUMENT", SPEC,
                c -> check(rawSetInput(c, "x", f32, SHAPE, false, false, 28)));
        inputRow("rank mismatch", n, "SHAPE_MISMATCH", SPEC,
                c -> check(rawSetInput(c, "x", f32, new long[] {6}, false, false, 24)));
        inputRow("type mismatch", n, "TYPE_MISMATCH", SPEC,
                c -> check(rawSetInput(c, "x", ScalarType.INT32.code(), SHAPE, false, false, 24)));
        inputRow("unknown name", n, "NOT_FOUND", SPEC,
                c -> check(rawSetInput(c, "nope", f32, SHAPE, false, false, 24)));
        inputRow("null data", n, "INVALID_ARGUMENT", SPEC,
                c -> check(rawSetInput(c, "x", f32, SHAPE, false, true, 24)));
        inputRow("misaligned shape pointer", n, "INVALID_ARGUMENT", SPEC,
                c -> check(rawSetInput(c, "x", f32, SHAPE, true, false, 24)));
        inputRow("zero dimension", n, "SHAPE_MISMATCH", SPEC,
                c -> check(rawSetInput(c, "x", f32, new long[] {2, 0}, false, false, 0)));
        inputRow("negative dimension", n, "SHAPE_MISMATCH", SPEC,
                c -> check(rawSetInput(c, "x", f32, new long[] {2, -3}, false, false, 24)));
        inputRow("dynamic shape whose element count overflows (d: 2^40 x 2^40)", n, "INVALID_ARGUMENT", SPEC_EXTRA,
                c -> check(rawSetInput(c, "d", f32, new long[] {1L << 40, 1L << 40}, false, false, 24)));
        inputRow("dynamic shape whose byte count overflows (d: 2^31 x 2^31)", n, "INVALID_ARGUMENT", SPEC_EXTRA,
                c -> check(rawSetInput(c, "d", f32, new long[] {1L << 31, 1L << 31}, false, false, 24)));
    }

    static void check(int status) {
        if (status != 0) {
            throw new NpuException(NpuException.Code.fromStatus(status), "native status " + status);
        }
    }

    // ---- output-side rows -----------------------------------------------------------------------------

    /** {@code calls}: the expected {output_descriptor, read_output} downcalls made by the refused operation. */
    static void outputRow(String id, String layer, String expected, long[] calls, Act prepare, long destinationBytes,
                          java.util.function.Function<MemorySegment, Act> refuse) {
        try (Ctx c = new Ctx(SPEC, true)) {
            if (prepare != null) {
                String prepared = outcome(prepare, c);
                assertThat(prepared).as(id + ": preparation").isEqualTo("OK");
            }
            MemorySegment destination = c.arena.allocate(Math.max(1, destinationBytes), 16)
                    .asSlice(0, destinationBytes);
            destination.fill(SENTINEL);
            long[] before = c.counters();
            long reads = readsOrMinus(c);
            long[] callsBefore = NativeBridge.get().transferCalls();
            String actual = outcome(refuse.apply(destination), c);
            long[] callsAfter = NativeBridge.get().transferCalls();
            long[] made = {callsAfter[1] - callsBefore[1], callsAfter[2] - callsBefore[2]};
            byte[] after = destination.toArray(ValueLayout.JAVA_BYTE);
            boolean sentinels = true;
            for (byte b : after) {
                sentinels &= b == SENTINEL;
            }
            long readsAfter = readsOrMinus(c);
            String boundary = "descriptor downcalls +" + made[0] + ", read downcalls +" + made[1] + ", bridge reads "
                    + reads + "->" + readsAfter;
            Row row = new Row(id, layer, expected, actual, boundary, sentinels && readsAfter == reads, c.recover());
            synchronized (ROWS) {
                ROWS.add(row);
            }
            assertThat(actual).as(row.line()).isEqualTo(expected);
            assertThat(sentinels).as(id + ": the destination is unchanged").isTrue();
            assertThat(readsAfter).as(id + ": no output copy was made or charged").isEqualTo(reads);
            assertThat(made).as(id + ": downcalls made {descriptor, read}").containsExactly(calls);
            assertThat(row.recovered()).as(id + ": the next valid operation succeeds").isTrue();
        }
    }

    private static long readsOrMinus(Ctx c) {
        try {
            return c.reads();
        } catch (RuntimeException e) {
            return -1;
        }
    }

    @Test
    void invalidDestinationsAreRefusedBeforeAnyCopy() {
        String j = "Java (TensorView.requireWritable, before the downcall)";
        String d = "Java (after the descriptor, before the read)";
        outputRow("overlapping destination [2,2] strides [1,1] elements", j, "INVALID_ARGUMENT", NONE, null, 16,
                m -> c -> c.session.readOutput("y", TensorView.of(m, ScalarType.FLOAT32, new long[] {2, 2},
                        new long[] {4, 4}, 0)));
        outputRow("higher-rank collision [2,3,2] strides [3,1,2] elements", j, "INVALID_ARGUMENT", NONE, null, 64,
                m -> c -> c.session.readOutput("y", TensorView.of(m, ScalarType.FLOAT32, new long[] {2, 3, 2},
                        new long[] {12, 4, 8}, 0)));
        outputRow("zero stride on a written dimension", j, "INVALID_ARGUMENT", NONE, null, 64,
                m -> c -> c.session.readOutput("y", TensorView.of(m, ScalarType.FLOAT32, SHAPE, new long[] {0, 4}, 0)));
        outputRow("read-only destination", j, "INVALID_ARGUMENT", NONE, null, 24,
                m -> c -> c.session.readOutput("y", TensorView.rowMajor(m.asReadOnly(), ScalarType.FLOAT32, SHAPE)));
        outputRow("destination confined to another thread", j, "INVALID_ARGUMENT", NONE, null, 24, m -> c -> {
            TensorView v = TensorView.rowMajor(m, ScalarType.FLOAT32, SHAPE);
            try {
                CompletableFuture.runAsync(() -> c.session.readOutput("y", v)).join();
            } catch (java.util.concurrent.CompletionException e) {
                throw e.getCause();
            }
        });
        // Never written or read: the bound is checked before the descriptor, and a wrongly accepted
        // view would still stop at the shape check, before any copy.
        outputRow("destination above the allocation bound (float32 [2^30])", j, "UNSUPPORTED", NONE, null, 24,
                m -> c -> c.session.readOutput("y", TensorView.of(MemorySegment.NULL.reinterpret(1L << 32),
                        ScalarType.FLOAT32, new long[] {1L << 30}, new long[] {4}, 0)));
        outputRow("destination shape mismatch ([3,2] for [2,3])", d, "SHAPE_MISMATCH", DESCRIBED, null, 24,
                m -> c -> c.session.readOutput("y", TensorView.rowMajor(m, ScalarType.FLOAT32, 3, 2)));
        outputRow("destination type mismatch (int32)", d, "TYPE_MISMATCH", DESCRIBED, null, 24,
                m -> c -> c.session.readOutput("y", TensorView.rowMajor(m, ScalarType.INT32, SHAPE)));
    }

    @Test
    void theBridgeRefusesUnreadableOutputs() {
        String n = "native (dnpu_session_output_descriptor / read_output)";
        outputRow("destination capacity too small (raw read_output, 23 for 24)", n, "BUFFER_TOO_SMALL", READ, null, 24,
                m -> c -> check(TestHooks.guardOf(c.session).call(h -> {
                    try (Arena a = Arena.ofConfined()) {
                        return NativeBridge.get().sessionReadOutput(h, a.allocateFrom("y"), m, 23);
                    }
                })));
        outputRow("interleaved output storage", n, "UNSUPPORTED", BOTH, c -> {
            TestHooks.injectOutput(c.model, "y", ScalarType.FLOAT32.code(), new long[] {2, 4}, null, 1, 2,
                    new byte[0]);
            c.session.submit();
            c.session.await();
        }, 32, m -> c -> c.session.readOutput("y", TensorView.rowMajor(m, ScalarType.FLOAT32, 2, 4)));
        outputRow("output type ABI 2 cannot transfer (float64)", n, "UNSUPPORTED", DESCRIBED, c -> {
            TestHooks.injectOutput(c.model, "y", TestHooks.TYPE_UNTRANSFERABLE, SHAPE, null, 0, 0, new byte[0]);
            c.session.submit();
            c.session.await();
        }, 48, m -> c -> c.session.output("y"));
        outputRow("read while a run is pending", n, "BUSY", DESCRIBED, c -> {
            TestHooks.arm(TestHooks.RUN_BEGIN);
            c.session.submit();
            assertThat(TestHooks.awaitParked(TestHooks.RUN_BEGIN, 10_000)).isTrue();
        }, 24, m -> c -> {
            try {
                c.session.readOutput("y", TensorView.rowMajor(m, ScalarType.FLOAT32, SHAPE));
            } finally {
                TestHooks.release(TestHooks.RUN_BEGIN);
                c.session.await();
            }
        });
    }

    @Test
    void noOutputBeforeACompletedRun() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            MemorySegment m = arena.allocate(24);
            m.fill(SENTINEL);
            String actual = outcome(c -> session.readOutput("y", TensorView.rowMajor(m, ScalarType.FLOAT32, SHAPE)), null);
            boolean unchanged = Arrays.equals(m.toArray(ValueLayout.JAVA_BYTE), filled(24));
            session.setInput("x", Tensor.of(ScalarType.FLOAT32, SHAPE, coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER)));
            Map<String, Tensor> out = session.run(Map.of("x", Tensor.of(ScalarType.FLOAT32, SHAPE,
                    coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER))));
            Row row = new Row("output before any completed run", "native (descriptor)", "NOT_FOUND", actual,
                    "no result published", unchanged, Arrays.equals(out.get("y").bytes(),
                    coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER)));
            synchronized (ROWS) {
                ROWS.add(row);
            }
            assertThat(actual).isEqualTo("NOT_FOUND");
            assertThat(unchanged).isTrue();
            assertThat(row.recovered()).isTrue();
        }
    }

    static byte[] filled(int n) {
        byte[] b = new byte[n];
        Arrays.fill(b, SENTINEL);
        return b;
    }

    @Test
    void validPaddedAndTransposedControlsSucceed() {
        try (Ctx c = new Ctx(SPEC, true)) {
            for (long[][] layout : new long[][][] {{{4, 16}, {16}}, {{32, 4}, {8}}, {{12, 4}, {0}}}) {
                MemorySegment m = c.arena.allocate(112, 16);
                m.fill(SENTINEL);
                TensorView v = TensorView.of(m, ScalarType.FLOAT32, SHAPE, layout[0], layout[1][0]);
                c.session.readOutput("y", v);
                long[] offsets = TransportFixtures.referenceOffsets(SHAPE, layout[0], layout[1][0]);
                byte[] after = m.toArray(ValueLayout.JAVA_BYTE);
                assertThat(TransportFixtures.gathered(after, 4, offsets)).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, TAG_BEFORE));
                assertThat(TransportFixtures.canariesIntact(after, TransportFixtures.covered(112, 4, offsets), SENTINEL)).isTrue();
            }
            synchronized (ROWS) {
                ROWS.add(new Row("valid controls: padded, transposed, offset destinations", "none", "OK", "OK",
                        "copied", true, true));
            }
        }
    }

    // ---- lifecycle rows ---------------------------------------------------------------------------------

    @Test
    void aClosedSessionIsClosedAndTheModelRecovers() {
        try (NpuModel model = TestHooks.transportModel(SPEC); Arena arena = Arena.ofConfined()) {
            NpuSession session = model.openSession("main");
            session.close();
            String actual = outcome(c -> session.setInput("x", TensorView.rowMajor(arena.allocate(24), ScalarType.FLOAT32,
                    SHAPE)), null);
            boolean recovered;
            try (NpuSession next = model.openSession("main")) {
                Map<String, Tensor> out = next.run(Map.of("x", Tensor.of(ScalarType.FLOAT32, SHAPE,
                        coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER))));
                recovered = Arrays.equals(out.get("y").bytes(), coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER));
            }
            Row row = new Row("closed session", "Java (HandleGuard)", "CLOSED", actual, "no native call", true, recovered);
            synchronized (ROWS) {
                ROWS.add(row);
            }
            assertThat(actual).isEqualTo("CLOSED");
            assertThat(recovered).isTrue();
        }
    }

    /**
     * A caller's shared arena closed by another thread while setInput reads it. Every outcome is
     * success or a typed INVALID_ARGUMENT; never an untyped exception or a crash; and every refusal
     * happened before the bridge allocated (native allocations equal successes).
     *
     * <p>Observed on Temurin 25.0.4, without this library: closing a shared arena during another
     * thread's access can leave that thread's interrupt status set (a standalone probe saw 1 to 4 in
     * 200 trials). The library neither sets nor clears it. This test waits without being
     * interruptible, then records and clears any such status after each trial, so it cannot leak
     * into later tests.
     */
    @Test
    void aCallerArenaClosedDuringTheCopyIsTypedOrHarmless() {
        try (NpuModel model = TestHooks.transportModel(spec(List.of(binding("x", ScalarType.FLOAT32,
                new long[] {256, 256}, null, null)), List.of(binding("y", ScalarType.FLOAT32, new long[] {256, 256},
                null, "x")))); NpuSession session = model.openSession("main")) {
            long allocationsBefore = TestHooks.transportCounters(model)[0];
            AtomicInteger ok = new AtomicInteger();
            AtomicInteger refused = new AtomicInteger();
            AtomicInteger interruptedByClose = new AtomicInteger();
            List<String> other = new ArrayList<>();
            assertThat(Thread.interrupted()).as("not interrupted before the trials").isFalse();
            for (int trial = 0; trial < 200; trial++) {
                Arena shared = Arena.ofShared();
                // A transposed view, so the gather walks element by element and the race window is wide.
                TensorView view = TensorView.of(shared.allocate(256 * 256 * 4, 16), ScalarType.FLOAT32,
                        new long[] {256, 256}, new long[] {4, 1024}, 0);
                CompletableFuture<Void> closer = CompletableFuture.runAsync(() -> {
                    Thread.onSpinWait();
                    try {
                        shared.close();
                    } catch (IllegalStateException e) {
                        // The arena is in use by an access; closing it later.
                    }
                });
                String result = outcome(c -> session.setInput("x", view), null);
                closer.join();
                if (Thread.interrupted()) {
                    interruptedByClose.incrementAndGet();
                }
                if (shared.scope().isAlive()) {
                    shared.close();
                }
                switch (result) {
                    case "OK" -> ok.incrementAndGet();
                    case "INVALID_ARGUMENT" -> refused.incrementAndGet();
                    default -> other.add(result);
                }
            }
            long allocations = TestHooks.transportCounters(model)[0] - allocationsBefore;
            Row row = new Row("caller arena closed during the copy (200 trials)", "Java (copy from caller memory)",
                    "OK or INVALID_ARGUMENT", "OK " + ok + ", INVALID_ARGUMENT " + refused + ", other " + other
                            + "; interrupt status left by the JDK's close " + interruptedByClose,
                    "native allocations " + allocations + " = successes " + ok, allocations == ok.get(),
                    outcome(c -> session.run(Map.of("x", Tensor.of(ScalarType.FLOAT32, new long[] {256, 256},
                            new byte[256 * 256 * 4]))), null).equals("OK"));
            synchronized (ROWS) {
                ROWS.add(row);
            }
            assertThat(other).as("no untyped outcome").isEmpty();
            assertThat(allocations).as("refusals happen before the bridge allocates").isEqualTo(ok.get());
            assertThat(row.recovered()).isTrue();
        }
    }

    // ---- timeout and failure cleanup -----------------------------------------------------------------

    @Test
    void aTimedOutWaitLeavesNoOutputAndCompletesLater() {
        try (Ctx c = new Ctx(SPEC, true)) {
            TestHooks.arm(TestHooks.RUN_BEGIN);
            c.session.setInput("x", c.view(TAG_AFTER));
            c.session.submit();
            assertThat(TestHooks.awaitParked(TestHooks.RUN_BEGIN, 10_000)).isTrue();
            boolean done = c.session.await(Duration.ofMillis(50));
            String during = outcome(x -> c.session.output("y"), c);
            TestHooks.release(TestHooks.RUN_BEGIN);
            c.session.await();
            boolean fresh = Arrays.equals(c.session.output("y").bytes(), coded(ScalarType.FLOAT32, SHAPE, TAG_AFTER));
            synchronized (ROWS) {
                ROWS.add(new Row("await timeout then completion", "native (await)", "timeout: false; read: BUSY",
                        "timeout: " + done + "; read: " + during, "run parked at RUN_BEGIN", true, fresh));
            }
            assertThat(done).isFalse();
            assertThat(during).isEqualTo("BUSY");
            assertThat(fresh).isTrue();
        }
    }
}
