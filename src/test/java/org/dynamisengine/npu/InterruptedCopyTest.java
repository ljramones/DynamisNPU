package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.dynamisengine.npu.TransportFixtures.coded;
import static org.dynamisengine.npu.TransportProofTest.binding;
import static org.dynamisengine.npu.TransportProofTest.spec;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.dynamisengine.npu.TransferLedger.Direction;
import org.dynamisengine.npu.TransferLedger.Entry;
import org.dynamisengine.npu.TransferLedger.Route;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N2 corrections, finding B: a strided copy between a caller view and staging stopped after exactly
 * k elements, before the next element's access, by the test version of {@link CopySeam}. Four kinds
 * of stop, for a noncontiguous gather (input) and a noncontiguous scatter (output):
 * <ul>
 *   <li>{@code real-close}: the copying thread waits at the stop while the test thread closes the view's
 *       shared arena, then goes on and meets the closed scope. The view's bytes belong to another arena
 *       the test owns, so they are observed after the close without touching a closed segment;
 *   <li>{@code injected}: the stop throws a test-only {@link IllegalStateException} subclass on the
 *       still-live view, so the storage is read directly afterwards;
 *   <li>{@code preclosed}: the arena is closed before the call;
 *   <li>{@code completed}: no stop; the arena is closed after the call returned. And {@code close-after-last}:
 *       the stop follows the last element, so the close comes after every access.
 * </ul>
 * Each row checks the typed outcome and its cause, that the stop fired, the written prefix (row-major
 * element order) and untouched rest, padding canaries, native calls, the binding or result, the
 * ledger's movement fields, the thread's interrupt status, and recovery. Rows go to
 * target/n2-evidence/n2c-interrupted-copies.tsv.
 */
@Tag("test-hooks")
class InterruptedCopyTest {

    static final ScalarType F32 = ScalarType.FLOAT32;
    static final long[] SHAPE = {8, 8};
    static final int N = 64;
    static final int W = 4;
    static final long DENSE = (long) N * W;
    /** Transposed with padding: element (i, j) at 12 + 8 i + 72 j; 4 bytes of padding after each. */
    static final long[] STRIDES = {8, 72};
    static final long OFFSET = 12;
    static final long BACKING = 600;
    static final byte CANARY = (byte) 0xA5;
    static final String SPEC = spec(List.of(binding("x", F32, SHAPE, null, null)),
            List.of(binding("y", F32, SHAPE, null, "x")));
    static final long[] OFFSETS = TransportFixtures.referenceOffsets(SHAPE, STRIDES, OFFSET);
    static final byte[] PRIOR = coded(F32, SHAPE, 0x11);
    static final byte[] DATA = coded(F32, SHAPE, 0x5D);
    static final List<String> ROWS = new ArrayList<>();

    /** A test-controlled failure, distinguishable from the JDK's own exception for a closed scope. */
    static final class InjectedFault extends IllegalStateException {
        InjectedFault(long k) {
            super("injected after " + k + " elements");
        }
    }

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
        assertThat(NpuRuntime.libraryIdentity().features() & NativeBridge.FEATURE_TEST_HOOKS)
                .as("this class needs the test-hook library").isNotZero();
    }

    @AfterEach
    void clean() {
        assertThat(CopySeam.disarm()).as("an armed stop that never fired").isFalse();
        assertThat(TestHooks.census()).as("{live handles, leases}").containsExactly(0, 0);
    }

    @AfterAll
    static void writeRows() {
        synchronized (ROWS) {
            if (!ROWS.isEmpty()) {
                List<String> lines = new ArrayList<>();
                lines.add("direction\tkind\tk\toutcome\tcause\tstop as planned (fired once if armed, never for controls)\tprefix elements\trest untouched\tpadding intact"
                        + "\tdowncalls {set_input, descriptor, read}\tbinding or result\tledger delta {attempts, completed,"
                        + " refused, java, bridge, partial, interrupted}\tinterrupt status\trecovered");
                lines.addAll(ROWS);
                TransportFixtures.evidence("n2c-interrupted-copies.tsv", lines);
                ROWS.clear();
            }
        }
    }

    static long resultSerial(NpuSession session) {
        Object serial = ((Map<?, ?>) Json.parseObject(session.reportJson())).get("result_serial");
        return serial == null ? -1 : ((Number) serial).longValue();
    }

    static long[] delta(Entry a, Entry b) {
        return new long[] {b.attempts() - a.attempts(), b.completed() - a.completed(), b.refused() - a.refused(),
            b.javaBytesCopied() - a.javaBytesCopied(), b.bridgeBytesCopied() - a.bridgeBytesCopied(),
            b.partialBytesCopied() - a.partialBytesCopied(), b.interruptedCopies() - a.interruptedCopies()};
    }

    /** Elements 0..k-1 of {@code dense} at their offsets, canaries elsewhere. */
    static byte[] expectedStorage(byte[] dense, long k) {
        byte[] s = new byte[(int) BACKING];
        Arrays.fill(s, CANARY);
        for (int e = 0; e < k; e++) {
            System.arraycopy(dense, e * W, s, (int) OFFSETS[e], W);
        }
        return s;
    }

    /** The number of leading elements of {@code storage} equal to {@code dense}'s, in row-major order. */
    static long prefix(byte[] storage, byte[] dense) {
        long k = 0;
        while (k < N && Arrays.equals(storage, (int) OFFSETS[(int) k], (int) OFFSETS[(int) k] + W, dense, (int) k * W,
                (int) k * W + W)) {
            k++;
        }
        return k;
    }

    enum Kind { REAL_CLOSE, INJECTED, PRECLOSED, COMPLETED, CLOSE_AFTER_LAST }

    record Result(String outcome, Throwable cause, boolean interruptedAfter) {
    }

    /**
     * Runs one case. Output (scatter): the session's result holds DATA and the view starts as canaries.
     * Input (gather): the binding holds PRIOR and the view holds DATA.
     */
    static void runCase(boolean scatter, Kind kind, long k, boolean interruptFlag) throws Exception {
        String name = scatter ? "y" : "x";
        Direction direction = scatter ? Direction.OUTPUT : Direction.INPUT;
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
             Arena owner = Arena.ofShared()) {
            if (scatter) {
                session.setInput("x", Tensor.of(F32, SHAPE, DATA));
                session.submit();
                session.await();
            } else {
                session.setInput("x", Tensor.of(F32, SHAPE, PRIOR));
            }
            MemorySegment backing = owner.allocate(BACKING, 16);
            backing.fill(CANARY);
            if (!scatter) {
                MemorySegment.copy(expectedStorage(DATA, N), 0, backing, ValueLayout.JAVA_BYTE, 0, (int) BACKING);
            }
            byte[] before = backing.toArray(ValueLayout.JAVA_BYTE);
            Arena viewArena = Arena.ofShared();
            TensorView view = TensorView.of(backing.reinterpret(viewArena, null), F32, SHAPE, STRIDES, OFFSET);
            if (kind == Kind.PRECLOSED) {
                viewArena.close();
            }
            Entry ledgerBefore = session.transferLedger().entry(name, direction, Route.VIEW);
            long[] calls = NativeBridge.get().transferCalls();
            long[] nativeBefore = TestHooks.transportCounters(model);
            long serial = resultSerial(session);
            long firedBefore = CopySeam.fired();

            AtomicBoolean reached = new AtomicBoolean();
            AtomicBoolean proceed = new AtomicBoolean();
            AtomicReference<Result> result = new AtomicReference<>();
            Runnable call = () -> {
                if (interruptFlag) {
                    Thread.currentThread().interrupt();
                }
                String outcome;
                Throwable cause = null;
                try {
                    if (scatter) {
                        session.readOutput(name, view);
                    } else {
                        session.setInput(name, view);
                    }
                    outcome = "OK";
                } catch (NpuException e) {
                    outcome = e.code().name();
                    cause = e.getCause();
                }
                result.set(new Result(outcome, cause, Thread.interrupted()));
            };
            Thread copier = new Thread(call, "copier-" + kind + "-" + k);
            if (kind == Kind.REAL_CLOSE || kind == Kind.CLOSE_AFTER_LAST) {
                CopySeam.arm(copier, scatter, k, done -> {
                    reached.set(true);
                    long deadline = System.nanoTime() + 10_000_000_000L;
                    while (!proceed.get()) {
                        if (System.nanoTime() > deadline) {
                            throw new AssertionError("the stop was never released");
                        }
                        Thread.onSpinWait();
                    }
                });
            } else if (kind == Kind.INJECTED) {
                CopySeam.arm(copier, scatter, k, done -> {
                    throw new InjectedFault(done);
                });
            }
            copier.start();
            if (kind == Kind.REAL_CLOSE || kind == Kind.CLOSE_AFTER_LAST) {
                long deadline = System.nanoTime() + 10_000_000_000L;
                while (!reached.get() && copier.isAlive() && System.nanoTime() < deadline) {
                    Thread.onSpinWait();
                }
                assertThat(reached.get()).as(kind + " k=" + k + ": the stop was reached").isTrue();
                viewArena.close();
                proceed.set(true);
            }
            copier.join(30_000);
            assertThat(copier.isAlive()).as("the copier finished").isFalse();
            if (viewArena.scope().isAlive() && kind != Kind.INJECTED) {
                viewArena.close();
            }
            Result r = result.get();
            boolean fired = CopySeam.fired() - firedBefore == (kind == Kind.PRECLOSED || kind == Kind.COMPLETED ? 0 : 1);
            // The bytes, through the owner: legal whether or not the view's arena is closed.
            byte[] storage = backing.toArray(ValueLayout.JAVA_BYTE);
            if (kind == Kind.INJECTED) {
                // Still live: the same bytes read through the view's own segment.
                assertThat(view.segment().toArray(ValueLayout.JAVA_BYTE)).isEqualTo(storage);
                viewArena.close();
            }
            long written = scatter ? prefix(storage, DATA) : -1;
            boolean[] covered = TransportFixtures.covered(BACKING, W, OFFSETS);
            boolean padding = TransportFixtures.canariesIntact(storage, covered, CANARY);
            long[] made = new long[3];
            long[] callsAfter = NativeBridge.get().transferCalls();
            for (int i = 0; i < 3; i++) {
                made[i] = callsAfter[i] - calls[i];
            }
            long[] nativeMade = TestHooks.transportCounters(model);
            nativeMade[0] -= nativeBefore[0];
            nativeMade[1] -= nativeBefore[1];
            long[] ledger = delta(ledgerBefore, session.transferLedger().entry(name, direction, Route.VIEW));
            String bindingOrResult;
            if (scatter) {
                bindingOrResult = "result_serial " + serial + "->" + resultSerial(session);
            } else {
                byte[] x = TestHooks.inputLogical(session, "x", DENSE);
                bindingOrResult = "x holds " + (Arrays.equals(x, PRIOR) ? "PRIOR" : Arrays.equals(x, DATA) ? "DATA" : "other");
            }
            // Recovery: the same transfer through valid memory.
            String recovered;
            try (Arena fresh = Arena.ofConfined()) {
                MemorySegment s = fresh.allocate(BACKING, 16);
                s.fill(CANARY);
                if (!scatter) {
                    MemorySegment.copy(expectedStorage(DATA, N), 0, s, ValueLayout.JAVA_BYTE, 0, (int) BACKING);
                }
                TensorView valid = TensorView.of(s, F32, SHAPE, STRIDES, OFFSET);
                if (scatter) {
                    session.readOutput(name, valid);
                    recovered = Arrays.equals(s.toArray(ValueLayout.JAVA_BYTE), expectedStorage(DATA, N)) ? "OK" : "WRONG";
                } else {
                    session.setInput(name, valid);
                    recovered = Arrays.equals(TestHooks.inputLogical(session, "x", DENSE), DATA) ? "OK" : "WRONG";
                }
            }
            String causeText = r.cause() == null ? "-" : r.cause() instanceof InjectedFault ? "InjectedFault"
                    : r.cause().getClass().getSimpleName() + ": " + r.cause().getMessage();
            String row = (scatter ? "output scatter" : "input gather") + "\t" + kind + "\t" + k + "\t" + r.outcome() + "\t"
                    + causeText + "\t" + fired + "\t" + (scatter ? written : "-") + "\t"
                    + (scatter ? Arrays.equals(storage, expectedStorage(DATA, written)) : Arrays.equals(storage, before))
                    + "\t" + padding + "\t" + Arrays.toString(made) + "\t" + bindingOrResult + "\t" + Arrays.toString(ledger)
                    + "\t" + (interruptFlag ? "set before, " + (r.interruptedAfter() ? "still set" : "CLEARED")
                            : (r.interruptedAfter() ? "SET" : "clear")) + "\t" + recovered;
            synchronized (ROWS) {
                ROWS.add(row);
            }

            // ---- the rule ----
            assertThat(fired).as(row + ": the stop fired as planned").isTrue();
            assertThat(padding).as(row + ": padding canaries").isTrue();
            assertThat(r.interruptedAfter()).as(row + ": interrupt status unchanged").isEqualTo(interruptFlag);
            assertThat(recovered).as(row + ": recovery").isEqualTo("OK");
            boolean fails = kind == Kind.REAL_CLOSE || kind == Kind.INJECTED || kind == Kind.PRECLOSED;
            assertThat(r.outcome()).as(row).isEqualTo(fails ? "INVALID_ARGUMENT" : "OK");
            if (kind == Kind.INJECTED) {
                assertThat(r.cause()).as(row + ": the injected fault is the cause").isInstanceOf(InjectedFault.class);
            } else if (kind == Kind.REAL_CLOSE) {
                assertThat(r.cause()).as(row + ": the JDK's closed-scope exception is the cause")
                        .isInstanceOf(IllegalStateException.class).isNotInstanceOf(InjectedFault.class);
            }
            long moved = kind == Kind.PRECLOSED ? 0 : (fails ? k : N) * (long) W;
            if (kind == Kind.PRECLOSED) {
                assertThat(ledger).as(row + ": a refusal only").containsExactly(0, 0, 1, 0, 0, 0, 0);
                assertThat(made).as(row + ": no transfer downcall").containsExactly(0, 0, 0);
            } else if (fails) {
                // Attempted, not completed; the k elements moved are counted as Java and partial bytes.
                assertThat(ledger).as(row + ": ledger").containsExactly(1, 0, 0, moved, scatter ? DENSE : 0, moved, 1);
            } else {
                assertThat(ledger).as(row + ": ledger").containsExactly(1, 1, 0, DENSE, DENSE, 0, 0);
            }
            if (scatter) {
                assertThat(written).as(row + ": elements written").isEqualTo(fails ? (kind == Kind.PRECLOSED ? 0 : k) : N);
                assertThat(storage).as(row + ": exactly that prefix, nothing after it")
                        .isEqualTo(expectedStorage(DATA, written));
                assertThat(bindingOrResult).as(row + ": the result is unchanged").isEqualTo("result_serial " + serial
                        + "->" + serial);
            } else {
                assertThat(storage).as(row + ": the source is unchanged").isEqualTo(before);
                if (fails) {
                    assertThat(made[0]).as(row + ": a failed gather never reaches set_input").isZero();
                    assertThat(nativeMade[0]).as(row + ": no native input write").isZero();
                    assertThat(bindingOrResult).as(row + ": the binding keeps its value").isEqualTo("x holds PRIOR");
                } else {
                    assertThat(bindingOrResult).isEqualTo("x holds DATA");
                }
            }
        }
    }

    @Test
    void anOutputScatterStoppedByARealCloseKeepsACountedPrefix() throws Exception {
        for (long k : new long[] {1, 17, 63}) {
            runCase(true, Kind.REAL_CLOSE, k, k == 17);
        }
    }

    @Test
    void anOutputScatterStoppedByAnInjectedFaultKeepsACountedPrefix() throws Exception {
        for (long k : new long[] {1, 17, 63}) {
            runCase(true, Kind.INJECTED, k, k == 17);
        }
    }

    @Test
    void anInputGatherStoppedByARealCloseInstallsNothing() throws Exception {
        for (long k : new long[] {1, 17, 63}) {
            runCase(false, Kind.REAL_CLOSE, k, k == 17);
        }
    }

    @Test
    void anInputGatherStoppedByAnInjectedFaultInstallsNothing() throws Exception {
        for (long k : new long[] {1, 17, 63}) {
            runCase(false, Kind.INJECTED, k, k == 17);
        }
    }

    @Test
    void controls() throws Exception {
        for (boolean scatter : new boolean[] {true, false}) {
            runCase(scatter, Kind.PRECLOSED, 0, false);
            runCase(scatter, Kind.COMPLETED, N, false);
            runCase(scatter, Kind.CLOSE_AFTER_LAST, N, false);
            runCase(scatter, Kind.COMPLETED, N, true);
        }
    }
}
