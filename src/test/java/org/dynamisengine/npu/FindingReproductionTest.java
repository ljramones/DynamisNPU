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
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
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
 * Reproductions of the two findings of the N2 review (corrections commission), written against the
 * public API of the reviewed candidate 7614f88049f3 so that they run unchanged before and after the
 * correction. Each records what it observed in target/n2-evidence/n2c-reproductions.tsv first and
 * asserts the corrected behaviour second: on the reviewed candidate the run is red, and the evidence
 * holds the actual pre-fix outcomes.
 *
 * <p>A: a binding name with an embedded U+0000 reaches the native binding named by its prefix on the
 * routes that do not resolve the name in Java. B: a strided output copy interrupted by a concurrent
 * close of the destination's arena leaves a written prefix, and the ledger does not count it.
 */
@Tag("test-hooks")
class FindingReproductionTest {

    static final ScalarType F32 = ScalarType.FLOAT32;
    static final long[] SHAPE = {2, 3};
    static final long DENSE = 24;
    static final String SPEC = spec(List.of(binding("x", F32, SHAPE, new long[] {4, 1}, null)),
            List.of(binding("y", F32, SHAPE, new long[] {1, 2}, "x")));
    static final byte SENTINEL = (byte) 0x5C;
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
    }

    @AfterAll
    static void writeEvidence() {
        synchronized (EVIDENCE) {
            if (!EVIDENCE.isEmpty()) {
                TransportFixtures.evidence("n2c-reproductions.tsv", EVIDENCE);
                EVIDENCE.clear();
            }
        }
    }

    static void record(String line) {
        synchronized (EVIDENCE) {
            EVIDENCE.add(line);
        }
    }

    /** A name as printable text: U+0000 as \0, other controls and surrogates as \\uXXXX. */
    static String shown(String name) {
        StringBuilder b = new StringBuilder();
        for (char c : name.toCharArray()) {
            if (c == 0) {
                b.append("\\0");
            } else if (c < 0x20 || Character.isSurrogate(c)) {
                b.append(String.format("\\u%04X", (int) c));
            } else {
                b.append(c);
            }
        }
        return b.toString();
    }

    static String outcome(Runnable call) {
        try {
            call.run();
            return "OK";
        } catch (NpuException e) {
            return e.code().name();
        } catch (RuntimeException e) {
            return e.getClass().getSimpleName();
        }
    }

    static long resultSerial(NpuSession session) {
        Object serial = ((Map<?, ?>) Json.parseObject(session.reportJson())).get("result_serial");
        return serial == null ? -1 : ((Number) serial).longValue();
    }

    static long[] minus(long[] a, long[] b) {
        long[] d = new long[a.length];
        for (int i = 0; i < a.length; i++) {
            d[i] = a[i] - b[i];
        }
        return d;
    }

    static String which(byte[] actual, byte[] a, byte[] b) {
        return Arrays.equals(actual, a) ? "A" : Arrays.equals(actual, b) ? "B" : "other";
    }

    static String ledger(Entry e) {
        return "refused " + e.refused() + ", attempts " + e.attempts() + ", completed " + e.completed() + ", copied "
                + e.javaBytesCopied();
    }

    // ---- A: binding identity ---------------------------------------------------------------------

    /** setInput(String, Tensor) and setInput(String, TensorView) under "x\0evil" after a valid x = A. */
    @Test
    void anInputNameWithAnEmbeddedNulNeverReachesTheBindingItsPrefixNames() {
        String bad = "x\0evil";
        byte[] a = coded(F32, SHAPE, 0x11);
        byte[] b = coded(F32, SHAPE, 0x22);
        List<String> wrong = new ArrayList<>();
        for (Route route : Route.values()) {
            try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
                 Arena arena = Arena.ofConfined()) {
                session.setInput("x", Tensor.of(F32, SHAPE, a));
                long[] calls = NativeBridge.get().transferCalls();
                long[] counters = TestHooks.transportCounters(model);
                Entry goodBefore = session.transferLedger().entry("x", Direction.INPUT, route);
                String got;
                if (route == Route.TENSOR) {
                    got = outcome(() -> session.setInput(bad, Tensor.of(F32, SHAPE, b)));
                } else {
                    MemorySegment s = arena.allocate(DENSE, 16);
                    MemorySegment.copy(b, 0, s, ValueLayout.JAVA_BYTE, 0, b.length);
                    got = outcome(() -> session.setInput(bad, TensorView.rowMajor(s, F32, SHAPE)));
                }
                long[] made = minus(NativeBridge.get().transferCalls(), calls);
                long[] native_ = minus(TestHooks.transportCounters(model), counters);
                String holds = which(TestHooks.inputLogical(session, "x", DENSE), a, b);
                Entry badEntry = session.transferLedger().entry(bad, Direction.INPUT, route);
                Entry goodAfter = session.transferLedger().entry("x", Direction.INPUT, route);
                session.submit();
                session.await();
                String result = which(session.output("y").bytes(), a, b);
                record("A\tsetInput(String, " + (route == Route.TENSOR ? "Tensor" : "TensorView") + ")\t" + shown(bad)
                        + "\t" + got + "\tset_input downcalls +" + made[0] + ", native input writes +" + native_[0]
                        + "\tbinding x holds " + holds + "\trun result y = " + result + "\tledger under the bad name: "
                        + ledger(badEntry) + "\tledger under x: " + (goodAfter.equals(goodBefore) ? "unchanged" : ledger(goodAfter)));
                String where = route + ": ";
                if (!got.equals("INVALID_ARGUMENT")) {
                    wrong.add(where + "expected INVALID_ARGUMENT, got " + got);
                }
                if (made[0] != 0 || native_[0] != 0) {
                    wrong.add(where + "native calls or writes were made: " + made[0] + "/" + native_[0]);
                }
                if (!holds.equals("A") || !result.equals("A")) {
                    wrong.add(where + "binding x holds " + holds + " and the run produced " + result);
                }
                if (badEntry.attempts() != 0 || badEntry.completed() != 0 || badEntry.javaBytesCopied() != 0) {
                    wrong.add(where + "accounting under the bad name: " + ledger(badEntry));
                }
                if (!goodAfter.equals(goodBefore)) {
                    wrong.add(where + "accounting under x changed: " + ledger(goodAfter));
                }
            }
        }
        assertThat(wrong).as("A, input routes").isEmpty();
    }

    /** output(String) and readOutput(String, TensorView) under "y\0evil" after a run with x = A. */
    @Test
    void anOutputNameWithAnEmbeddedNulReadsNothing() {
        String bad = "y\0evil";
        byte[] a = coded(F32, SHAPE, 0x11);
        List<String> wrong = new ArrayList<>();
        for (Route route : Route.values()) {
            try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
                 Arena arena = Arena.ofConfined()) {
                session.setInput("x", Tensor.of(F32, SHAPE, a));
                session.submit();
                session.await();
                MemorySegment destination = arena.allocate(DENSE, 16);
                destination.fill(SENTINEL);
                long[] calls = NativeBridge.get().transferCalls();
                long serial = resultSerial(session);
                AtomicReference<byte[]> returned = new AtomicReference<>();
                String got = route == Route.TENSOR
                        ? outcome(() -> returned.set(session.output(bad).bytes()))
                        : outcome(() -> session.readOutput(bad, TensorView.rowMajor(destination, F32, SHAPE)));
                long[] made = minus(NativeBridge.get().transferCalls(), calls);
                byte[] after = destination.toArray(ValueLayout.JAVA_BYTE);
                boolean sentinels = true;
                for (byte v : after) {
                    sentinels &= v == SENTINEL;
                }
                Entry badEntry = session.transferLedger().entry(bad, Direction.OUTPUT, route);
                String received = route == Route.TENSOR
                        ? (returned.get() == null ? "nothing" : "a tensor holding " + which(returned.get(), a, new byte[0]))
                        : (sentinels ? "destination unchanged" : "destination written (" + which(after, a, new byte[0]) + ")");
                record("A\t" + (route == Route.TENSOR ? "output(String)" : "readOutput(String, TensorView)") + "\t"
                        + shown(bad) + "\t" + got + "\tdescriptor downcalls +" + made[1] + ", read downcalls +" + made[2]
                        + "\t" + received + "\tresult_serial " + serial + "->" + resultSerial(session)
                        + "\tledger under the bad name: " + ledger(badEntry));
                String where = route + ": ";
                if (!got.equals("INVALID_ARGUMENT")) {
                    wrong.add(where + "expected INVALID_ARGUMENT, got " + got);
                }
                if (made[1] != 0 || made[2] != 0) {
                    wrong.add(where + "native calls were made: descriptor " + made[1] + ", read " + made[2]);
                }
                if (!sentinels || returned.get() != null) {
                    wrong.add(where + received);
                }
                if (badEntry.attempts() != 0 || badEntry.completed() != 0 || badEntry.javaBytesCopied() != 0) {
                    wrong.add(where + "accounting under the bad name: " + ledger(badEntry));
                }
            }
        }
        assertThat(wrong).as("A, output routes").isEmpty();
    }

    /** run(Map) with the malformed name: already resolved in Java on the reviewed candidate; recorded for completeness. */
    @Test
    void aRunRequestWithAnEmbeddedNulWritesNothing() {
        String bad = "x\0evil";
        byte[] a = coded(F32, SHAPE, 0x11);
        byte[] b = coded(F32, SHAPE, 0x22);
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main")) {
            session.setInput("x", Tensor.of(F32, SHAPE, a));
            long[] calls = NativeBridge.get().transferCalls();
            long[] counters = TestHooks.transportCounters(model);
            String got = outcome(() -> session.run(Map.of(bad, Tensor.of(F32, SHAPE, b))));
            long[] made = minus(NativeBridge.get().transferCalls(), calls);
            long[] native_ = minus(TestHooks.transportCounters(model), counters);
            String holds = which(TestHooks.inputLogical(session, "x", DENSE), a, b);
            record("A\trun(Map)\t" + shown(bad) + "\t" + got + "\tset_input downcalls +" + made[0] + ", native writes +"
                    + native_[0] + ", runs +" + native_[1] + "\tbinding x holds " + holds);
            assertThat(made[0]).as("no input downcall").isZero();
            assertThat(native_).as("{writes, runs}").containsExactly(0, 0);
            assertThat(holds).isEqualTo("A");
            assertThat(got).isEqualTo("INVALID_ARGUMENT");
        }
    }

    // ---- B: interrupted strided output copy ------------------------------------------------------

    static final long[] BIG = {256, 256};
    static final String BIG_SPEC = spec(List.of(binding("x", F32, BIG, null, null)),
            List.of(binding("y", F32, BIG, null, "x")));

    /**
     * A transposed destination of 65,536 float32 elements whose bytes belong to an arena the test owns
     * (A); the view reaches them through a shared arena (B) that another thread closes at a random
     * moment of the copy. Reading the bytes through A afterwards is legal and shows what the copy
     * wrote. Each trial is classified: complete, untouched, or a written prefix (in row-major order)
     * with everything after it untouched. The ledger's Java bytes for a failed attempt must account
     * for the prefix (exactly, or one element short when the close lands inside an element's access).
     */
    @Test
    void aDestinationClosedDuringTheScatterKeepsOnlyACountedPrefix() throws InterruptedException {
        int width = 4;
        long n = BIG[0] * BIG[1];
        long[] strides = {width, width * BIG[0]};
        long bytes = n * width;
        byte[] expected = coded(F32, BIG, 0x4B);
        long[] offsets = TransportFixtures.referenceOffsets(BIG, strides, 0);
        int trials = 200;
        int complete = 0;
        int untouched = 0;
        int partial = 0;
        int interrupts = 0;
        int exact = 0;
        int oneShort = 0;
        List<String> wrong = new ArrayList<>();
        List<Long> prefixes = new ArrayList<>();
        try (NpuModel model = TestHooks.transportModel(BIG_SPEC); NpuSession session = model.openSession("main");
             Arena owner = Arena.ofConfined()) {
            session.setInput("x", Tensor.of(F32, BIG, expected));
            session.submit();
            session.await();
            MemorySegment backing = owner.allocate(bytes, 16);
            // The shortest of a few complete copies (after warm-up) sets the range of close delays.
            long calibration = Long.MAX_VALUE;
            for (int w = 0; w < 8; w++) {
                Arena b = Arena.ofShared();
                MemorySegment view = backing.reinterpret(b, null);
                long t0 = System.nanoTime();
                session.readOutput("y", TensorView.of(view, F32, BIG, strides, 0));
                calibration = Math.min(calibration, System.nanoTime() - t0);
                b.close();
            }
            java.util.Random random = new java.util.Random(0x4E32C);
            for (int t = 0; t < trials; t++) {
                backing.fill(SENTINEL);
                Arena b = Arena.ofShared();
                MemorySegment view = backing.reinterpret(b, null);
                long delay = (long) (random.nextDouble() * calibration * 1.2);
                CountDownLatch start = new CountDownLatch(1);
                Thread closer = new Thread(() -> {
                    try {
                        start.await();
                    } catch (InterruptedException e) {
                        return;
                    }
                    long until = System.nanoTime() + delay;
                    while (System.nanoTime() < until) {
                        Thread.onSpinWait();
                    }
                    b.close();
                }, "closer-" + t);
                closer.start();
                Entry before = session.transferLedger().entry("y", Direction.OUTPUT, Route.VIEW);
                TensorView destination = TensorView.of(view, F32, BIG, strides, 0);
                start.countDown();
                String got = outcome(() -> session.readOutput("y", destination));
                closer.join(TimeUnit.SECONDS.toMillis(30));
                if (Thread.interrupted()) {
                    interrupts++;
                }
                assertThat(closer.isAlive()).as("closer finished").isFalse();
                Entry after = session.transferLedger().entry("y", Direction.OUTPUT, Route.VIEW);
                long copied = after.javaBytesCopied() - before.javaBytesCopied();
                // The prefix: elements in row-major order that hold the output, then only sentinels.
                long prefix = 0;
                while (prefix < n && elementIs(backing, offsets[(int) prefix], expected, prefix * width, width)) {
                    prefix++;
                }
                boolean rest = true;
                for (long e = prefix; e < n && rest; e++) {
                    rest = elementIsSentinel(backing, offsets[(int) e], width);
                }
                if (!rest) {
                    wrong.add("trial " + t + ": bytes written after the prefix of " + prefix + " elements");
                }
                if (got.equals("OK")) {
                    complete++;
                    if (prefix != n) {
                        wrong.add("trial " + t + ": OK but only " + prefix + " elements written");
                    }
                } else if (got.equals("INVALID_ARGUMENT")) {
                    if (prefix == 0) {
                        untouched++;
                    } else {
                        partial++;
                        prefixes.add(prefix);
                    }
                    long shortBy = prefix * width - copied;
                    if (shortBy == 0) {
                        exact++;
                    } else if (shortBy == width) {
                        oneShort++;
                    }
                    if (shortBy != 0 && shortBy != width) {
                        wrong.add("trial " + t + ": " + prefix + " elements (" + prefix * width
                                + " bytes) written, the ledger counts " + copied + " Java bytes for the failed attempt");
                    }
                } else {
                    wrong.add("trial " + t + ": unexpected outcome " + got);
                }
            }
        }
        long minPrefix = prefixes.stream().mapToLong(Long::longValue).min().orElse(0);
        long maxPrefix = prefixes.stream().mapToLong(Long::longValue).max().orElse(0);
        record("B\treadOutput(String, TensorView) transposed [256,256] float32, destination arena closed by another thread"
                + "\t" + trials + " trials\tcomplete " + complete + ", untouched " + untouched + ", written prefix " + partial
                + " (elements " + minPrefix + ".." + maxPrefix + " of " + n + ")\tinterrupt status left by the JDK's close "
                + interrupts + "\tledger exact " + exact + ", one element short " + oneShort + "\tledger mismatches " + wrong.stream().filter(w -> w.contains("ledger")).count()
                + "\tother defects " + wrong.stream().filter(w -> !w.contains("ledger")).count());
        assertThat(wrong).as("B: written prefixes and their accounting").isEmpty();
    }

    static boolean elementIs(MemorySegment backing, long offset, byte[] expected, long at, int width) {
        for (int i = 0; i < width; i++) {
            if (backing.get(ValueLayout.JAVA_BYTE, offset + i) != expected[(int) at + i]) {
                return false;
            }
        }
        return true;
    }

    static boolean elementIsSentinel(MemorySegment backing, long offset, int width) {
        for (int i = 0; i < width; i++) {
            if (backing.get(ValueLayout.JAVA_BYTE, offset + i) != SENTINEL) {
                return false;
            }
        }
        return true;
    }
}
