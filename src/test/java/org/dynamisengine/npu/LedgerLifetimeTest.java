package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.dynamisengine.npu.TransportFixtures.coded;
import static org.dynamisengine.npu.TransportProofTest.binding;
import static org.dynamisengine.npu.TransportProofTest.spec;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.TransferLedger.Direction;
import org.dynamisengine.npu.TransferLedger.Entry;
import org.dynamisengine.npu.TransferLedger.Route;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N2.4: copies, lifetimes and cleanup. The Java ledger and the bridge's report are reconciled with
 * expectations computed here, independently, for a sequence that includes refused transfers and
 * repeated reads. Lifetimes: caller memory may change or close after an input copy; outputs stay
 * valid after another run, after the session and model close, and after the source arena closes.
 * Results replaced by a same-size result of another shape are never mistaken for it. Resource counts
 * return to their baseline after failure, timeout, double close and partial initialization. This is
 * evidence for the tested paths, not a claim of leak freedom.
 */
@Tag("test-hooks")
class LedgerLifetimeTest {

    static final long[] SHAPE = {2, 3};
    static final long[] NATIVE_IN = {4, 1};
    static final long[] NATIVE_OUT = {1, 2};
    static final String SPEC = spec(List.of(binding("x", ScalarType.FLOAT32, SHAPE, NATIVE_IN, null)),
            List.of(binding("y", ScalarType.FLOAT32, SHAPE, NATIVE_OUT, "x")));
    static final List<String> EVIDENCE = new ArrayList<>();

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
        assertThat(NpuRuntime.libraryIdentity().features() & NativeBridge.FEATURE_TEST_HOOKS)
                .as("this class needs the test-hook library").isNotZero();
    }

    @AfterEach
    void nothingLeaks() {
        assertThat(TestHooks.census()).as("{live handles, leases}").containsExactly(0, 0);
        if (!EVIDENCE.isEmpty()) {
            TransportFixtures.evidence("n2-4-ledger-lifetimes.tsv", EVIDENCE);
            EVIDENCE.clear();
        }
    }

    static TensorView view(Arena arena, int tag) {
        byte[] dense = coded(ScalarType.FLOAT32, SHAPE, tag);
        MemorySegment s = arena.allocate(dense.length, 16);
        MemorySegment.copy(dense, 0, s, ValueLayout.JAVA_BYTE, 0, dense.length);
        return TensorView.rowMajor(s, ScalarType.FLOAT32, SHAPE);
    }

    @SuppressWarnings("unchecked")
    static Object at(Object node, String... path) {
        for (String key : path) {
            node = ((Map<String, Object>) node).get(key);
        }
        return node;
    }

    static long num(Object node, String... path) {
        return ((Number) at(node, path)).longValue();
    }

    /** Expected entry; every field is computed by the caller from the test's own sequence. */
    static void expectEntry(TransferLedger ledger, Entry expected) {
        Entry e = ledger.entry(expected.binding(), expected.direction(), expected.route());
        EVIDENCE.add("ledger\t" + e);
        assertThat(e).isEqualTo(expected);
    }

    /** Bytes a NUL-terminated UTF-8 copy of a binding name takes (FFM's string conversion). */
    static long cName(String name) {
        return name.getBytes(java.nio.charset.StandardCharsets.UTF_8).length + 1L;
    }

    /** Temporaries of one input transfer: the name and the shape (one long per dimension). */
    static long inputTemporaries(String name, int rank) {
        return cName(name) + 8L * Math.max(1, rank);
    }

    /** Temporaries of one output transfer: the name and the descriptor's out-parameters. */
    static long outputTemporaries(String name) {
        return cName(name) + 4 + 4 + 8L * NativeBridge.MAX_RANK + 8;
    }

    @Test
    void ledgerAndReportReconcileWithIndependentExpectations() {
        TestHooks.ArrayLayout in = TestHooks.arrayLayout(ScalarType.FLOAT32.code(), SHAPE, NATIVE_IN);
        TestHooks.ArrayLayout out = TestHooks.arrayLayout(ScalarType.FLOAT32.code(), SHAPE, NATIVE_OUT);
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            // 1. Tensor input (24 bytes): staging 24, copied 24.
            session.setInput("x", Tensor.of(ScalarType.FLOAT32, SHAPE, coded(ScalarType.FLOAT32, SHAPE, 0x3D)));
            // 2. View input, transposed caller layout: staging 24, gathered 24.
            MemorySegment t = arena.allocate(24, 16);
            byte[] dense = coded(ScalarType.FLOAT32, SHAPE, 0x3E);
            long[] tStrides = {4, 8};
            long[] offsets = TransportFixtures.referenceOffsets(SHAPE, tStrides, 0);
            MemorySegment.copy(TransportFixtures.placed(dense, 4, offsets, 24, (byte) 0), 0, t, ValueLayout.JAVA_BYTE, 0, 24);
            session.setInput("x", TensorView.of(t, ScalarType.FLOAT32, SHAPE, tStrides, 0));
            // 3. Java refusal (type): nothing staged, nothing native.
            assertThatThrownBy(() -> session.setInput("x", TensorView.rowMajor(arena.allocate(24), ScalarType.INT32, SHAPE)))
                    .isInstanceOf(NpuException.class);
            // 4. Native refusal (a tensor whose bytes disagree with its shape): staged and copied, then refused.
            assertThatThrownBy(() -> session.setInput("x", Tensor.adopt(ScalarType.FLOAT32, SHAPE, new byte[20])))
                    .isInstanceOf(NpuException.class).extracting(e -> ((NpuException) e).code())
                    .isEqualTo(NpuException.Code.INVALID_ARGUMENT);
            session.submit();
            session.await();
            // 5. View output read.
            MemorySegment o = arena.allocate(24, 16);
            session.readOutput("y", TensorView.rowMajor(o, ScalarType.FLOAT32, SHAPE));
            assertThat(o.toArray(ValueLayout.JAVA_BYTE)).isEqualTo(dense);
            // 6. Two heap reads.
            assertThat(session.output("y").bytes()).isEqualTo(dense);
            assertThat(session.output("y").bytes()).isEqualTo(dense);
            // 7. A refused view read (shape): described, not staged, not copied.
            assertThatThrownBy(() -> session.readOutput("y", TensorView.rowMajor(arena.allocate(24), ScalarType.FLOAT32, 3, 2)))
                    .isInstanceOf(NpuException.class);
            // 8. A refused native read (capacity 23): nothing copied or charged.
            int status = TestHooks.guardOf(session).call(h -> {
                try (Arena a = Arena.ofConfined()) {
                    return NativeBridge.get().sessionReadOutput(h, a.allocateFrom("y"), a.allocate(24), 23);
                }
            });
            assertThat(status).isEqualTo(NpuException.Code.BUFFER_TOO_SMALL.status());

            // Expectations from the sequence above. Fields: refused, attempts, completed, logical, accessible
            // extent, staging, temporaries, Java bytes copied, heap bytes, bridge bytes, partial bytes, interrupted
            // copies. Bridge bytes count only the native copies that succeeded.
            long inTmp = inputTemporaries("x", SHAPE.length);
            long outTmp = outputTemporaries("y");
            long transposedExtent = TransportFixtures.referenceExtent(SHAPE, tStrides, 0, 4);
            TransferLedger ledger = session.transferLedger();
            // Steps 1 and 4: two staged tensors, the second refused by the bridge after staging.
            expectEntry(ledger, new Entry("x", Direction.INPUT, Route.TENSOR, 0, 2, 1, 24 + 20, 24 + 20, 24 + 20,
                    2 * inTmp, 24 + 20, 0, 24, 0, 0));
            // Steps 2 and 3: one gathered view, one view refused by Java before any allocation.
            expectEntry(ledger, new Entry("x", Direction.INPUT, Route.VIEW, 1, 1, 1, 24, transposedExtent, 24, inTmp,
                    24, 0, 24, 0, 0));
            // Steps 5 and 7: one scattered read, one refused after the descriptor call (its temporaries count).
            expectEntry(ledger, new Entry("y", Direction.OUTPUT, Route.VIEW, 1, 1, 1, 24, 24, 24, 2 * outTmp, 24, 0, 24, 0, 0));
            // Step 6: two heap reads, each a new 24-byte array.
            expectEntry(ledger, new Entry("y", Direction.OUTPUT, Route.TENSOR, 0, 2, 2, 48, 48, 48, 2 * outTmp, 48, 48, 48, 0, 0));
            assertThat(ledger.entries()).hasSize(4);

            Map<String, Object> report = Json.parseObject(session.reportJson());
            EVIDENCE.add("report\t" + Json.write(report));
            assertThat(num(report, "input_writes")).as("successful native input writes").isEqualTo(2);
            assertThat(num(report, "input_bytes_copied")).isEqualTo(48);
            assertThat(num(report, "output_reads")).as("successful native output reads").isEqualTo(3);
            assertThat(num(report, "output_bytes_copied")).isEqualTo(72);
            assertThat(num(report, "copies_of_replaced_results")).isZero();
            // Native storage: steps 1 and 2 each obtained an array; step 4 was refused before allocation.
            assertThat(num(report, "input_storage_allocations")).isEqualTo(2);
            assertThat(num(report, "input_storage_bytes_allocated")).isEqualTo(2 * in.storageBytes());
            assertThat(num(report, "input_storage_allocations_discarded")).isZero();
            // The input value record (ABI 2 keys unchanged, N2 keys added).
            assertThat(num(report, "inputs", "x", "bytes")).isEqualTo(24);
            assertThat(num(report, "inputs", "x", "copies")).isEqualTo(1);
            assertThat(at(report, "inputs", "x", "native_strides_elements")).isEqualTo(List.of(4L, 1L));
            assertThat(at(report, "inputs", "x", "native_strides_bytes")).isEqualTo(List.of(16L, 4L));
            assertThat(num(report, "inputs", "x", "layout_extent_bytes")).isEqualTo(28);
            assertThat(num(report, "inputs", "x", "native_storage_bytes")).isEqualTo(in.storageBytes());
            assertThat(num(report, "inputs", "x", "bytes_copied")).isEqualTo(24);
            assertThat(at(report, "inputs", "x", "storage_owner")).isEqualTo("bridge");
            assertThat(at(report, "inputs", "x", "native_layout_row_major")).isEqualTo(false);
            // The output value record.
            assertThat(num(report, "outputs", "y", "copies")).isEqualTo(3);
            assertThat(num(report, "outputs", "y", "bytes_copied")).isEqualTo(72);
            assertThat(at(report, "outputs", "y", "native_strides_bytes")).isEqualTo(List.of(4L, 8L));
            assertThat(num(report, "outputs", "y", "native_storage_bytes")).isEqualTo(out.storageBytes());
            assertThat(at(report, "outputs", "y", "storage_owner")).isEqualTo("runtime");
        }
    }

    /**
     * A partial failure after the bridge obtained storage (a planted refusal), then a rejected Java
     * transfer, then a recovery: Java staged and copied the payload of the failed attempt, the bridge
     * allocated and discarded its storage and copied nothing, and the recovery is charged once.
     */
    @Test
    void aRefusalAfterNativeAllocationIsChargedAndDiscarded() {
        TestHooks.ArrayLayout in = TestHooks.arrayLayout(ScalarType.FLOAT32.code(), SHAPE, NATIVE_IN);
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            TestHooks.plantFault(TestHooks.FAULT_REFUSE_AFTER_ALLOCATION, TestHooks.FAULT_INPUT, "x", null);
            assertThatThrownBy(() -> session.setInput("x", view(arena, 0x3D)))
                    .isInstanceOf(NpuException.class).extracting(e -> ((NpuException) e).code())
                    .isEqualTo(NpuException.Code.INVALID_ARGUMENT);
            Map<String, Object> failed = Json.parseObject(session.reportJson());
            assertThat(num(failed, "input_storage_allocations")).isEqualTo(1);
            assertThat(num(failed, "input_storage_bytes_allocated")).isEqualTo(in.storageBytes());
            assertThat(num(failed, "input_storage_allocations_discarded")).isEqualTo(1);
            assertThat(num(failed, "input_writes")).isZero();
            assertThat(num(failed, "input_bytes_copied")).as("nothing is charged for a discarded write").isZero();
            assertThat(at(failed, "inputs")).as("no value record for a discarded write").isEqualTo(Map.of());
            // A rejected transfer (a closed caller arena) adds a refusal and nothing else.
            Arena closed = Arena.ofConfined();
            TensorView gone = view(closed, 0x3D);
            closed.close();
            assertThatThrownBy(() -> session.setInput("x", gone)).isInstanceOf(NpuException.class);
            // Recovery: the same binding set again, then run and read twice.
            session.setInput("x", view(arena, 0x3E));
            session.submit();
            session.await();
            assertThat(session.output("y").bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3E));
            assertThat(session.output("y").bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3E));

            long inTmp = inputTemporaries("x", SHAPE.length);
            TransferLedger ledger = session.transferLedger();
            expectEntry(ledger, new Entry("x", Direction.INPUT, Route.VIEW, 1, 2, 1, 48, 48, 48, 2 * inTmp, 48, 0, 24, 0, 0));
            expectEntry(ledger, new Entry("y", Direction.OUTPUT, Route.TENSOR, 0, 2, 2, 48, 48, 48,
                    2 * outputTemporaries("y"), 48, 48, 48, 0, 0));
            Map<String, Object> report = Json.parseObject(session.reportJson());
            EVIDENCE.add("partial\t" + Json.write(report));
            assertThat(num(report, "input_storage_allocations")).isEqualTo(2);
            assertThat(num(report, "input_storage_bytes_allocated")).isEqualTo(2 * in.storageBytes());
            assertThat(num(report, "input_storage_allocations_discarded")).isEqualTo(1);
            assertThat(num(report, "input_writes")).isEqualTo(1);
            assertThat(num(report, "input_bytes_copied")).isEqualTo(24);
            assertThat(num(report, "output_reads")).as("repeated reads each copy").isEqualTo(2);
            assertThat(num(report, "output_bytes_copied")).isEqualTo(48);
            assertThat(num(report, "inputs", "x", "copies")).isEqualTo(1);
        }
    }

    @Test
    void callerInputMemoryMayChangeOrCloseAfterTheCopy() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main")) {
            Arena source = Arena.ofConfined();
            TensorView v = view(source, 0x3D);
            session.setInput("x", v);
            v.segment().fill((byte) 0x11);              // changed after the copy
            source.close();                             // and released
            session.submit();
            session.await();
            assertThat(session.output("y").bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3D));
            EVIDENCE.add("lifetime\tinput memory changed and closed after setInput: run used the copied values");
        }
    }

    @Test
    void outputsStayValidAfterAnotherRunAndAfterEverythingCloses() {
        Arena keep = Arena.ofConfined();
        MemorySegment destination = keep.allocate(24, 16);
        Tensor heap;
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main")) {
            try (Arena source = Arena.ofConfined()) {
                session.setInput("x", view(source, 0x3D));
                session.submit();
                session.await();
            }
            session.readOutput("y", TensorView.rowMajor(destination, ScalarType.FLOAT32, SHAPE));
            heap = session.output("y");
            try (Arena source = Arena.ofConfined()) {
                session.setInput("x", view(source, 0x3F));
                session.submit();
                session.await();
            }
            byte[] first = coded(ScalarType.FLOAT32, SHAPE, 0x3D);
            assertThat(destination.toArray(ValueLayout.JAVA_BYTE)).as("after another run").isEqualTo(first);
            assertThat(heap.bytes()).as("after another run").isEqualTo(first);
            assertThat(session.output("y").bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3F));
        }
        assertThat(destination.toArray(ValueLayout.JAVA_BYTE)).as("after session and model close")
                .isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3D));
        assertThat(heap.bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3D));
        keep.close();
        EVIDENCE.add("lifetime\toutputs valid after another run, after session/model close, after source arenas closed");
    }

    @Test
    void aSameSizeResultOfAnotherShapeReplacesTheOldOneVisibly() {
        String spec = spec(List.of(binding("a", ScalarType.FLOAT32, new long[] {1}, null, null)),
                List.of(binding("y", ScalarType.FLOAT32, new long[] {-1, -1}, null, null)));
        try (NpuModel model = TestHooks.transportModel(spec); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            long[] first = {2, 6};
            long[] second = {3, 4};
            TestHooks.injectOutput(model, "y", ScalarType.FLOAT32.code(), first, null, 0, 0,
                    coded(ScalarType.FLOAT32, first, 0x3D));
            session.run(Map.of("a", Tensor.ofFloat32(new long[] {1}, new float[] {0})));
            MemorySegment old = arena.allocate(48, 16);
            session.readOutput("y", TensorView.rowMajor(old, ScalarType.FLOAT32, first));
            long serial = num(Json.parseObject(session.reportJson()), "result_serial");

            TestHooks.injectOutput(model, "y", ScalarType.FLOAT32.code(), second, null, 0, 0,
                    coded(ScalarType.FLOAT32, second, 0x3F));
            session.run(Map.of("a", Tensor.ofFloat32(new long[] {1}, new float[] {0})));
            MemorySegment stale = arena.allocate(48, 16);
            stale.fill((byte) 0x5A);
            assertThatThrownBy(() -> session.readOutput("y", TensorView.rowMajor(stale, ScalarType.FLOAT32, first)))
                    .isInstanceOf(NpuException.class).extracting(e -> ((NpuException) e).code())
                    .isEqualTo(NpuException.Code.SHAPE_MISMATCH);
            byte[] untouched = new byte[48];
            java.util.Arrays.fill(untouched, (byte) 0x5A);
            assertThat(stale.toArray(ValueLayout.JAVA_BYTE)).isEqualTo(untouched);
            Tensor now = session.output("y");
            assertThat(now.shape()).containsExactly(3, 4);
            assertThat(now.bytes()).isEqualTo(coded(ScalarType.FLOAT32, second, 0x3F));
            assertThat(now.bytes()).isNotEqualTo(old.toArray(ValueLayout.JAVA_BYTE));
            assertThat(num(Json.parseObject(session.reportJson()), "result_serial")).isEqualTo(serial + 1);
            EVIDENCE.add("replacement\t[2,6] then [3,4], 48 bytes each: old-shape view refused SHAPE_MISMATCH, unchanged; "
                    + "new shape and contents read; result_serial " + serial + "->" + (serial + 1));
        }
    }

    @Test
    void independentSessionsKeepIndependentInputsOutputsAndLedgers() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession a = model.openSession("main");
             NpuSession b = model.openSession("main"); Arena arena = Arena.ofConfined()) {
            a.setInput("x", view(arena, 0x3D));
            b.setInput("x", view(arena, 0x3F));
            a.submit();
            b.submit();
            b.await();
            a.await();
            assertThat(a.output("y").bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3D));
            assertThat(b.output("y").bytes()).isEqualTo(coded(ScalarType.FLOAT32, SHAPE, 0x3F));
            assertThat(a.transferLedger().entry("x", Direction.INPUT, Route.VIEW).attempts()).isEqualTo(1);
            assertThat(b.transferLedger().entry("x", Direction.INPUT, Route.VIEW).attempts()).isEqualTo(1);
            assertThat(num(Json.parseObject(a.reportJson()), "output_reads")).isEqualTo(1);
            assertThat(num(Json.parseObject(b.reportJson()), "output_reads")).isEqualTo(1);
        }
    }

    @Test
    void resourceCountsReturnToBaselineAfterFailureTimeoutDoubleCloseAndPartialInitialization() {
        long[] baseline = TestHooks.census();
        // Failure: a run that fails.
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_FAIL_RUN, 2, 3); NpuSession s = model.openSession("main")) {
            s.setInput("x", Tensor.ofFloat32(SHAPE, new float[6]));
            s.submit();
            assertThatThrownBy(s::await).isInstanceOf(NpuException.class).extracting(e -> ((NpuException) e).code())
                    .isEqualTo(NpuException.Code.EXECUTION_FAILED);
        }
        assertThat(TestHooks.census()).as("after a failed run").isEqualTo(baseline);
        // Timeout, then completion.
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession s = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            s.setInput("x", view(arena, 0x3D));
            TestHooks.arm(TestHooks.RUN_BEGIN);
            s.submit();
            assertThat(TestHooks.awaitParked(TestHooks.RUN_BEGIN, 10_000)).isTrue();
            assertThat(s.await(Duration.ofMillis(20))).isFalse();
            assertThatThrownBy(s::close).isInstanceOf(NpuException.class).extracting(e -> ((NpuException) e).code())
                    .isEqualTo(NpuException.Code.BUSY);
            TestHooks.release(TestHooks.RUN_BEGIN);
            s.await();
        }
        assertThat(TestHooks.census()).as("after a timeout").isEqualTo(baseline);
        // Double close.
        NpuModel model = TestHooks.transportModel(SPEC);
        NpuSession s = model.openSession("main");
        s.close();
        s.close();
        model.close();
        model.close();
        assertThat(TestHooks.census()).as("after double close").isEqualTo(baseline);
        // Partial initialization: the session fails to open.
        try (NpuModel failing = TestHooks.model(TestHooks.FLAG_FAIL_SESSION_OPEN, 2, 3)) {
            assertThatThrownBy(() -> failing.openSession("main")).isInstanceOf(NpuException.class);
        }
        assertThat(TestHooks.census()).as("after a failed session open").isEqualTo(baseline);
        EVIDENCE.add("cleanup\tcensus back to " + java.util.Arrays.toString(baseline)
                + " after failure, timeout, double close and partial initialization (tested paths only)");
    }
}
