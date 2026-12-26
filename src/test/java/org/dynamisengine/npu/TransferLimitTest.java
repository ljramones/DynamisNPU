package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportProofTest.binding;
import static org.dynamisengine.npu.TransportProofTest.spec;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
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
 * N2.1 per-transfer limit (Addendum 2, item 1): 2,147,483,639 bytes of dense payload. The boundary
 * is checked below, at and above the limit without allocating a large buffer. Views use zero strides
 * over one byte, or a segment reinterpreted from {@link MemorySegment#NULL} that is never accessed.
 * The limit is charged on the dense payload, not on the strided extent or the segment's capacity. An
 * oversized request fails with UNSUPPORTED before any downcall and is recorded as a refusal. An
 * at-limit destination passes the check and stops at the next step (the output descriptor), before
 * any staging allocation. An at-limit input would allocate its staging, so that path is checked on the
 * decision function alone.
 */
@Tag("test-hooks")
class TransferLimitTest {

    static final long LIMIT = 2_147_483_639L;
    static final List<String> EVIDENCE = new ArrayList<>();
    /** d: dynamic uint8 input; y: dynamic uint8 output. No run is ever made. */
    static final String SPEC = spec(List.of(binding("d", ScalarType.UINT8, new long[] {-1}, null, null)),
            List.of(binding("y", ScalarType.UINT8, new long[] {-1}, null, "d")));

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
        assertThat(NpuRuntime.libraryIdentity().features() & NativeBridge.FEATURE_TEST_HOOKS)
                .as("this class needs the test-hook library").isNotZero();
    }

    @AfterEach
    void evidence() {
        assertThat(TestHooks.census()).as("{live handles, leases}").containsExactly(0, 0);
        if (!EVIDENCE.isEmpty()) {
            TransportFixtures.evidence("n2-1-transfer-limit.tsv", EVIDENCE);
            EVIDENCE.clear();
        }
    }

    static String decide(long denseBytes) {
        try {
            NpuSession.requireWithinBound("limit", denseBytes);
            return "within";
        } catch (NpuException e) {
            return e.code().name();
        }
    }

    @Test
    void theLimitIsTheDocumentedPolicyValue() {
        assertThat(NpuSession.MAX_TRANSFER_BYTES).isEqualTo(LIMIT).isEqualTo((1L << 31) - 9);
        EVIDENCE.add("policy\tMAX_TRANSFER_BYTES\t" + NpuSession.MAX_TRANSFER_BYTES);
    }

    @Test
    void theLimitIsChargedOnTheDensePayloadBelowAtAndAbove() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment one = arena.allocate(1);
            MemorySegment four = arena.allocate(4, 4);
            record Probe(String id, TensorView view, long dense, long extent, String expected) {
            }
            long f32 = LIMIT / 4;   // 536,870,909 elements: 2,147,483,636 bytes
            List<Probe> probes = List.of(
                    new Probe("uint8 broadcast, limit - 1", TensorView.of(one, ScalarType.UINT8, new long[] {LIMIT - 1},
                            new long[] {0}, 0), LIMIT - 1, 1, "within"),
                    new Probe("uint8 broadcast, at the limit", TensorView.of(one, ScalarType.UINT8, new long[] {LIMIT},
                            new long[] {0}, 0), LIMIT, 1, "within"),
                    new Probe("uint8 broadcast, limit + 1", TensorView.of(one, ScalarType.UINT8, new long[] {LIMIT + 1},
                            new long[] {0}, 0), LIMIT + 1, 1, "UNSUPPORTED"),
                    new Probe("float32 broadcast, largest multiple of 4 within", TensorView.of(four, ScalarType.FLOAT32,
                            new long[] {f32}, new long[] {0}, 0), 4 * f32, 4, "within"),
                    new Probe("float32 broadcast, one element more", TensorView.of(four, ScalarType.FLOAT32,
                            new long[] {f32 + 1}, new long[] {0}, 0), 4 * (f32 + 1), 4, "UNSUPPORTED"),
                    new Probe("uint8 [2] with a 3 GiB extent (segment capacity above the limit)",
                            TensorView.of(MemorySegment.NULL.reinterpret(3L << 30), ScalarType.UINT8, new long[] {2},
                                    new long[] {(3L << 30) - 1}, 0), 2, 3L << 30, "within"));
            for (Probe p : probes) {
                String decision = decide(p.view().denseBytes());
                EVIDENCE.add("decision\t" + p.id() + "\tdense=" + p.view().denseBytes() + "\textent=" + p.view().extentBytes()
                        + "\t" + decision);
                assertThat(p.view().denseBytes()).as(p.id() + " dense").isEqualTo(p.dense());
                assertThat(p.view().extentBytes()).as(p.id() + " extent").isEqualTo(p.extent());
                assertThat(decision).as(p.id()).isEqualTo(p.expected());
            }
        }
    }

    @Test
    void anOversizedInputIsUnsupportedBeforeAnyDowncallAndIsRecordedAsARefusal() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            TensorView above = TensorView.of(arena.allocate(1), ScalarType.UINT8, new long[] {LIMIT + 1},
                    new long[] {0}, 0);
            long[] before = NativeBridge.get().transferCalls();
            NpuException e = thrown(() -> session.setInput("d", above));
            long[] after = NativeBridge.get().transferCalls();
            assertThat(e.code()).isEqualTo(NpuException.Code.UNSUPPORTED);
            assertThat(after).as("{set_input, descriptor, read_output} calls").containsExactly(before);
            assertThat(session.transferLedger().entry("d", Direction.INPUT, Route.VIEW))
                    .isEqualTo(new Entry("d", Direction.INPUT, Route.VIEW, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
            Map<String, Object> report = Json.parseObject(session.reportJson());
            assertThat(LedgerLifetimeTest.num(report, "input_writes")).isZero();
            assertThat(LedgerLifetimeTest.num(report, "input_storage_allocations")).isZero();
            EVIDENCE.add("input\tuint8 [" + (LIMIT + 1) + "] broadcast\t" + e.code() + "\tdowncalls "
                    + Arrays.toString(subtract(after, before)) + "\tledger refused 1, nothing staged or allocated");
        }
    }

    @Test
    void destinationsAtOrBelowTheLimitPassItAndAnOversizedOneIsRefusedBeforeAnyDowncall() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main")) {
            long refused = 0;
            for (long n : new long[] {LIMIT - 1, LIMIT, LIMIT + 1}) {
                // Never accessed: the session has no completed run, so the descriptor refuses first.
                TensorView destination = TensorView.rowMajor(MemorySegment.NULL.reinterpret(n), ScalarType.UINT8, n);
                long[] before = NativeBridge.get().transferCalls();
                NpuException e = thrown(() -> session.readOutput("y", destination));
                long[] calls = subtract(NativeBridge.get().transferCalls(), before);
                refused++;
                EVIDENCE.add("output\tuint8 [" + n + "]\t" + e.code() + "\tdowncalls " + Arrays.toString(calls));
                if (n <= LIMIT) {
                    assertThat(e.code()).as("past the limit, stopped by the descriptor").isEqualTo(NpuException.Code.NOT_FOUND);
                    assertThat(calls).containsExactly(0, 1, 0);
                } else {
                    assertThat(e.code()).isEqualTo(NpuException.Code.UNSUPPORTED);
                    assertThat(calls).containsExactly(0, 0, 0);
                }
            }
            Entry y = session.transferLedger().entry("y", Direction.OUTPUT, Route.VIEW);
            assertThat(y.refused()).isEqualTo(refused);
            assertThat(y.attempts()).as("no staging was ever allocated").isZero();
            assertThat(y.stagingBytesAllocated()).isZero();
            assertThat(y.temporaryBytesAllocated()).as("two descriptor calls' temporaries")
                    .isEqualTo(2 * LedgerLifetimeTest.outputTemporaries("y"));
        }
    }

    /** The NpuException the action throws; fails the test if it returns or throws anything else. */
    static NpuException thrown(Runnable action) {
        try {
            action.run();
        } catch (NpuException e) {
            return e;
        }
        throw new AssertionError("expected an NpuException");
    }

    static long[] subtract(long[] a, long[] b) {
        long[] out = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            out[i] = a[i] - b[i];
        }
        return out;
    }
}
