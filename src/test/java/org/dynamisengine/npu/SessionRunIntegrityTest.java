package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.time.Duration;
import java.util.AbstractMap;
import java.util.AbstractSet;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiConsumer;
import java.util.function.IntConsumer;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N1 session corrections, findings A and B, through the Java API against the test-hook library
 * (synthetic models; no Core AI model is loaded).
 *
 * <p>A: a compound {@link NpuSession#run} keeps the session open from its first look at the
 * caller's map to its last output copy. A {@link StepGate} parks the run between two native
 * steps, and native counters confirm where, so each race is forced rather than hoped for.
 *
 * <p>B: run takes one snapshot of the caller's map and validates all of it before it writes any
 * input, so an incomplete or invalid request writes and submits nothing, on a fresh or a reused
 * session, and no later run can consume a binding left by an earlier one.
 */
@Tag("test-hooks")
class SessionRunIntegrityTest {

    private static final Duration WAIT = Duration.ofSeconds(10);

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

    // ---- A: lifetime across the whole compound run -------------------------------------------

    @Test
    void closeBetweenTheLastInputAndSubmitIsBusyAndTheRunCompletes() throws Exception {
        try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
            Tensor x = coded(2, 4, 1f);
            raceCloseAt(model, session, "submit", 1, Map.of("x", x), x, new long[] {1, 0}, 0);
            stillUsableThenReleased(session, coded(2, 4, 50f));
        }
    }

    @Test
    void closeBetweenTwoInputsIsBusyAndTheRunCompletes() throws Exception {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 4);
             NpuSession session = model.openSession("main")) {
            Tensor x = coded(2, 4, 1f);
            Tensor w = coded(2, 4, 100f);
            raceCloseAt(model, session, "setInput", 2, ordered("x", x, "w", w), sum(x, w), new long[] {1, 0}, 0);
            Tensor x2 = coded(2, 4, 7f);
            Tensor w2 = coded(2, 4, 700f);
            assertThat(session.run(ordered("x", x2, "w", w2)).get("y")).isEqualTo(sum(x2, w2));
            session.close();
            assertThat(outcome(() -> session.run(ordered("x", x2, "w", w2)))).isEqualTo("CLOSED");
        }
    }

    @Test
    void closeBetweenAwaitAndOutputIsBusyAndTheRunCompletes() throws Exception {
        try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
            Tensor x = coded(2, 4, 1f);
            raceCloseAt(model, session, "output", 1, Map.of("x", x), x, new long[] {1, 1}, 1);
            stillUsableThenReleased(session, coded(2, 4, 50f));
        }
    }

    @Test
    void callsFromTheCallersMapDuringItsOwnRunAreBusyAndTheRunCompletes() throws Exception {
        try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
            Tensor mine = coded(2, 4, 1f);
            Tensor other = coded(2, 4, 300f);
            Map<String, String> seen = new LinkedHashMap<>();
            ScriptedMap request = new ScriptedMap(List.of(entry("x", mine)), List.of(), index -> {
                seen.put("run", outcome(() -> session.run(Map.of("x", other))));
                seen.put("setInput", outcome(() -> session.setInput("x", other)));
                seen.put("await", outcome(() -> session.await(Duration.ZERO)));
                seen.put("output", outcome(() -> session.output("y")));
                seen.put("close", outcome(session::close));
            });
            List<Map<String, Tensor>> result = new ArrayList<>();
            String outer = outcome(() -> result.add(session.run(request)));
            assertThat(seen).as("same-thread calls from the caller's map while its run owns the session")
                    .containsExactly(Map.entry("run", "BUSY"), Map.entry("setInput", "BUSY"),
                            Map.entry("await", "BUSY"), Map.entry("output", "BUSY"), Map.entry("close", "BUSY"));
            assertThat(outer).as("the outer run").isEqualTo("OK");
            assertThat(result.getFirst().get("y")).isEqualTo(mine);
            assertThat(TestHooks.counters(model)).as("{writes, runs}: only the outer run's").containsExactly(1, 1);
            stillUsableThenReleased(session, coded(2, 4, 50f));
        }
    }

    @Test
    void aThrowingInputMapLeavesTheSessionUnownedAndClosable() throws Exception {
        try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
            Tensor x = coded(2, 4, 1f);
            ScriptedMap request = new ScriptedMap(List.of(entry("x", x)), List.of(), index -> {
                throw new IllegalStateException("caller failure");
            });
            assertThat(outcome(() -> session.run(request))).isEqualTo("IllegalStateException");
            assertThat(TestHooks.counters(model)).as("{writes, runs}").containsExactly(0, 0);
            releasedOnEveryPath(session, x);
        }
    }

    @Test
    void aFailedRunLeavesTheSessionUnownedAndClosable() throws Exception {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_FAIL_RUN, 2, 4); NpuSession session = model.openSession("main")) {
            Tensor x = coded(2, 4, 1f);
            assertThat(outcome(() -> session.run(Map.of("x", x)))).isEqualTo("EXECUTION_FAILED");
            assertThat(async(() -> outcome(() -> session.run(Map.of("x", x)))).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                    .as("another thread can own the session").isEqualTo("EXECUTION_FAILED");
            assertThat(async(() -> outcome(session::close)).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                    .as("another thread can close it").isEqualTo("OK");
            assertThat(outcome(() -> session.run(Map.of("x", x)))).isEqualTo("CLOSED");
        }
    }

    @Test
    void aCloseBetweenSeparateLowLevelCallsStillEndsTheSequence() throws Exception {
        try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
            session.setInput("x", coded(2, 4, 1f));
            assertThat(async(() -> outcome(session::close)).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                    .as("separate calls are separate operations").isEqualTo("OK");
            assertThat(outcome(session::submit)).isEqualTo("CLOSED");
        }
    }

    // ---- B: one validated snapshot, written in full or not at all ----------------------------

    @Test
    void invalidRequestsAreRejectedBeforeAnyWriteOnFreshAndReusedSessions() throws Exception {
        Tensor good = coded(2, 4, 1f);
        Map<String, List<Map.Entry<String, Tensor>>> cases = new LinkedHashMap<>();
        cases.put("missing x", List.of());
        cases.put("unknown name beside x", List.of(entry("x", good), entry("q", good)));
        cases.put("unknown name only", List.of(entry("q", good)));
        cases.put("null tensor", List.of(entry("x", null)));
        cases.put("null name", List.of(entry(null, good)));
        cases.put("x given twice", List.of(entry("x", good), entry("x", coded(2, 4, 9f))));
        cases.put("wrong type", List.of(entry("x", Tensor.ofInt32(new long[] {2, 4}, new int[8]))));
        cases.put("wrong rank", List.of(entry("x", Tensor.ofFloat32(new long[] {8}, new float[8]))));
        cases.put("wrong dimensions", List.of(entry("x", Tensor.ofFloat32(new long[] {4, 2}, new float[8]))));
        cases.put("wrong byte count", List.of(entry("x", Tensor.adopt(ScalarType.FLOAT32, new long[] {2, 4}, new byte[16]))));
        Map<String, String> expected = Map.of(
                "missing x", "INVALID_ARGUMENT", "unknown name beside x", "NOT_FOUND", "unknown name only", "NOT_FOUND",
                "null tensor", "INVALID_ARGUMENT", "null name", "INVALID_ARGUMENT", "x given twice", "INVALID_ARGUMENT",
                "wrong type", "TYPE_MISMATCH", "wrong rank", "SHAPE_MISMATCH", "wrong dimensions", "SHAPE_MISMATCH",
                "wrong byte count", "INVALID_ARGUMENT");
        List<String> wrong = new ArrayList<>();
        for (boolean reused : new boolean[] {false, true}) {
            for (var c : cases.entrySet()) {
                try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
                    Tensor earlier = coded(2, 4, 500f);
                    if (reused) {
                        session.run(Map.of("x", earlier));
                    }
                    long[] before = TestHooks.counters(model);
                    long serial = report(session, "result_serial");
                    String got = outcome(() -> session.run(new ScriptedMap(c.getValue(), c.getValue(), i -> { })));
                    long[] after = TestHooks.counters(model);
                    String where = (reused ? "reused" : "fresh") + " session, " + c.getKey() + ": ";
                    if (!got.equals(expected.get(c.getKey()))) {
                        wrong.add(where + "expected " + expected.get(c.getKey()) + ", got " + got);
                    }
                    if (after[0] != before[0] || after[1] != before[1]) {
                        wrong.add(where + (after[0] - before[0]) + " writes and " + (after[1] - before[1]) + " runs");
                    }
                    if (report(session, "result_serial") != serial) {
                        wrong.add(where + "a result was published");
                    }
                    Tensor next = coded(2, 4, 900f);
                    String recovery = outcome(() -> assertThat(session.run(Map.of("x", next)).get("y")).isEqualTo(next));
                    if (!recovery.equals("OK")) {
                        wrong.add(where + "the next valid run gave " + recovery);
                    }
                }
            }
        }
        assertThat(wrong).as("cases that wrote, submitted, or failed with another outcome").isEmpty();
    }

    @Test
    void aBadFinalEntryWritesAndSubmitsNothing() throws Exception {
        for (boolean reused : new boolean[] {false, true}) {
            try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 4);
                 NpuSession session = model.openSession("main")) {
                Tensor x = coded(2, 4, 1f);
                Tensor w = coded(2, 4, 100f);
                if (reused) {
                    assertThat(session.run(ordered("x", x, "w", w)).get("y")).isEqualTo(sum(x, w));
                }
                long[] before = TestHooks.counters(model);
                Tensor wBad = Tensor.ofFloat32(new long[] {4, 2}, new float[8]);
                assertThat(outcome(() -> session.run(ordered("x", coded(2, 4, 3f), "w", wBad))))
                        .as("reused=%s", reused).isEqualTo("SHAPE_MISMATCH");
                assertThat(outcome(() -> session.run(ordered("x", coded(2, 4, 3f)))))
                        .as("reused=%s, w omitted", reused).isEqualTo("INVALID_ARGUMENT");
                assertThat(TestHooks.counters(model)).as("reused=%s: {writes, runs} unchanged", reused)
                        .containsExactly(before[0], before[1]);
                Tensor x2 = coded(2, 4, 40f);
                Tensor w2 = coded(2, 4, 4000f);
                assertThat(session.run(ordered("x", x2, "w", w2)).get("y")).isEqualTo(sum(x2, w2));
            }
        }
    }

    @Test
    void aPartialNativeWriteFailureLeavesNothingForALaterRunToConsume() throws Exception {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 4);
             NpuSession session = model.openSession("main")) {
            Tensor x1 = coded(2, 4, 1f);
            Tensor w1 = coded(2, 4, 100f);
            assertThat(session.run(ordered("x", x1, "w", w1)).get("y")).isEqualTo(sum(x1, w1));
            long[] before = TestHooks.counters(model);

            Tensor x2 = coded(2, 4, 1000f);
            Tensor w2 = coded(2, 4, 5000f);
            TestHooks.failNextInputWrite(model, "w");
            assertThat(outcome(() -> session.run(ordered("x", x2, "w", w2))))
                    .as("w's native write is refused after x's succeeded").isEqualTo("UNSUPPORTED");
            long[] failed = TestHooks.counters(model);
            assertThat(failed).as("{writes, runs}: x2 installed, nothing submitted")
                    .containsExactly(before[0] + 1, before[1]);

            assertThat(outcome(() -> session.run(Map.of("x", x2))))
                    .as("an incomplete request cannot run x2 against the stale w1").isEqualTo("INVALID_ARGUMENT");
            assertThat(TestHooks.counters(model)).as("{writes, runs}").containsExactly(failed[0], failed[1]);

            Tensor x3 = coded(2, 4, 20000f);
            Tensor w3 = coded(2, 4, 40000f);
            assertThat(session.run(ordered("x", x3, "w", w3)).get("y"))
                    .as("recovery: a complete run computes from its own inputs only").isEqualTo(sum(x3, w3));
            assertThat(TestHooks.counters(model)).containsExactly(failed[0] + 2, failed[1] + 1);
        }
    }

    @Test
    void theRequestIsOneTraversalOfTheCallersMap() throws Exception {
        try (NpuModel model = TestHooks.model(0, 2, 4); NpuSession session = model.openSession("main")) {
            Tensor first = coded(2, 4, 1f);
            Tensor second = coded(2, 4, 900f);
            ScriptedMap changing = new ScriptedMap(List.of(entry("x", first)), List.of(entry("x", second)), i -> { });
            assertThat(session.run(changing).get("y")).as("the traversed request").isEqualTo(first);
            assertThat(changing.traversals.get()).as("traversals of the caller's map").isEqualTo(1);
            assertThat(changing.lookups.get()).as("lookups in the caller's map").isZero();

            ScriptedMap vanishing = new ScriptedMap(List.of(entry("x", second)), List.of(), i -> { });
            assertThat(session.run(vanishing).get("y")).isEqualTo(second);
            assertThat(vanishing.traversals.get()).isEqualTo(1);
            assertThat(vanishing.lookups.get()).isZero();
        }
    }

    @Test
    void lowLevelBindingsStillPersistBetweenSeparateCalls() throws Exception {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 4);
             NpuSession session = model.openSession("main")) {
            Tensor x1 = coded(2, 4, 1f);
            Tensor w1 = coded(2, 4, 100f);
            session.setInput("x", x1);
            session.setInput("w", w1);
            session.submit();
            session.await();
            assertThat(session.output("y")).isEqualTo(sum(x1, w1));
            Tensor x2 = coded(2, 4, 60f);
            session.setInput("x", x2);
            session.submit();
            session.await();
            assertThat(session.output("y")).as("the low-level path reuses w1 by design").isEqualTo(sum(x2, w1));
        }
    }

    // ---- helpers ------------------------------------------------------------------------------

    /**
     * Parks a run of {@code request} at the {@code occurrence}-th entry into {@code step}, checks
     * the native counters and result serial there, races a close from another thread, and
     * requires that the close return BUSY while the run is still parked and that the run then
     * return its own result.
     */
    private static void raceCloseAt(NpuModel model, NpuSession session, String step, int occurrence,
                                    Map<String, Tensor> request, Tensor expected, long[] countersAtGate,
                                    long serialAtGate) throws Exception {
        StepGate gate = StepGate.install(session, step, occurrence);
        Future<Map<String, Tensor>> running = async(() -> session.run(request));
        String close;
        try {
            assertThat(gate.awaitParked(WAIT)).as("the run reached %s #%d", step, occurrence).isTrue();
            assertThat(TestHooks.counters(model)).as("{writes, runs} at %s #%d", step, occurrence)
                    .containsExactly(countersAtGate);
            assertThat(report(session, "result_serial")).as("result serial at %s #%d", step, occurrence)
                    .isEqualTo(serialAtGate);
            close = async(() -> outcome(session::close)).get(WAIT.toSeconds(), TimeUnit.SECONDS);
            assertThat(gate.holding()).as("the close returned while the run was still parked").isTrue();
        } finally {
            gate.resume();
        }
        assertThat(close).as("a close racing the run at %s #%d", step, occurrence).isEqualTo("BUSY");
        assertThat(running.get(WAIT.toSeconds(), TimeUnit.SECONDS).get("y")).as("the run's own result").isEqualTo(expected);
        assertThat(gate.holdExpired()).isFalse();
        assertThat(session.isClosed()).isFalse();
    }

    private static void stillUsableThenReleased(NpuSession session, Tensor x) {
        assertThat(session.run(Map.of("x", x)).get("y")).as("the session stays usable").isEqualTo(x);
        session.close();
        assertThat(session.isClosed()).isTrue();
        assertThat(outcome(() -> session.run(Map.of("x", x)))).isEqualTo("CLOSED");
        assertThat(outcome(session::close)).as("close is idempotent").isEqualTo("OK");
    }

    private static void releasedOnEveryPath(NpuSession session, Tensor x) throws Exception {
        assertThat(async(() -> session.run(Map.of("x", x)).get("y")).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                .as("another thread can own the session").isEqualTo(x);
        assertThat(async(() -> outcome(session::close)).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                .as("another thread can close it").isEqualTo("OK");
        assertThat(outcome(() -> session.run(Map.of("x", x)))).isEqualTo("CLOSED");
        assertThat(outcome(session::close)).isEqualTo("OK");
    }

    /** "OK", the NpuException code, or the simple name of any other exception. */
    private static String outcome(ThrowingRunnable call) {
        try {
            call.run();
            return "OK";
        } catch (NpuException e) {
            return e.code().name();
        } catch (Throwable t) {
            return t.getClass().getSimpleName();
        }
    }

    @FunctionalInterface
    private interface ThrowingRunnable {
        void run() throws Exception;
    }

    private static <T> Future<T> async(Callable<T> call) {
        return Executors.newVirtualThreadPerTaskExecutor().submit(call);
    }

    /** Coordinate-coded float32 values: element i holds base + i. */
    private static Tensor coded(long rows, long cols, float base) {
        float[] values = new float[(int) (rows * cols)];
        for (int i = 0; i < values.length; i++) {
            values[i] = base + i;
        }
        return Tensor.ofFloat32(new long[] {rows, cols}, values);
    }

    private static Tensor sum(Tensor a, Tensor b) {
        float[] x = a.toFloatArray();
        float[] w = b.toFloatArray();
        float[] y = new float[x.length];
        for (int i = 0; i < y.length; i++) {
            y[i] = x[i] + w[i];
        }
        return Tensor.ofFloat32(a.shape(), y);
    }

    private static Map<String, Tensor> ordered(Object... namesAndTensors) {
        Map<String, Tensor> map = new LinkedHashMap<>();
        for (int i = 0; i < namesAndTensors.length; i += 2) {
            map.put((String) namesAndTensors[i], (Tensor) namesAndTensors[i + 1]);
        }
        return map;
    }

    private static Map.Entry<String, Tensor> entry(String name, Tensor tensor) {
        return new AbstractMap.SimpleImmutableEntry<>(name, tensor);
    }

    @SuppressWarnings("unchecked")
    private static long report(NpuSession session, String... path) {
        Object node = Json.parseObject(session.reportJson());
        for (String key : path) {
            node = ((Map<String, Object>) node).get(key);
        }
        return node == null ? -1 : ((Number) node).longValue();
    }

    /**
     * A caller-controlled map. Its first traversal yields {@code first} (duplicate and null names
     * allowed) and calls {@code beforeEntry} before each entry; any later traversal yields
     * {@code later}; lookups answer from {@code later}. It counts traversals and lookups.
     */
    private static final class ScriptedMap extends AbstractMap<String, Tensor> {
        final AtomicInteger traversals = new AtomicInteger();
        final AtomicInteger lookups = new AtomicInteger();
        private final List<Map.Entry<String, Tensor>> first;
        private final List<Map.Entry<String, Tensor>> later;
        private final IntConsumer beforeEntry;

        ScriptedMap(List<Map.Entry<String, Tensor>> first, List<Map.Entry<String, Tensor>> later, IntConsumer beforeEntry) {
            this.first = first;
            this.later = later;
            this.beforeEntry = beforeEntry;
        }

        @Override
        public Set<Map.Entry<String, Tensor>> entrySet() {
            boolean isFirst = traversals.getAndIncrement() == 0;
            List<Map.Entry<String, Tensor>> face = isFirst ? first : later;
            return new AbstractSet<>() {
                @Override
                public Iterator<Map.Entry<String, Tensor>> iterator() {
                    Iterator<Map.Entry<String, Tensor>> it = face.iterator();
                    return new Iterator<>() {
                        private int index;

                        @Override
                        public boolean hasNext() {
                            return it.hasNext();
                        }

                        @Override
                        public Map.Entry<String, Tensor> next() {
                            if (isFirst) {
                                beforeEntry.accept(index);
                            }
                            index++;
                            return it.next();
                        }
                    };
                }

                @Override
                public int size() {
                    return face.size();
                }
            };
        }

        @Override
        public void forEach(BiConsumer<? super String, ? super Tensor> action) {
            for (Map.Entry<String, Tensor> e : entrySet()) {
                action.accept(e.getKey(), e.getValue());
            }
        }

        @Override
        public Tensor get(Object key) {
            lookups.incrementAndGet();
            return lookup().get(key);
        }

        @Override
        public boolean containsKey(Object key) {
            lookups.incrementAndGet();
            return lookup().containsKey(key);
        }

        private Map<String, Tensor> lookup() {
            Map<String, Tensor> map = new HashMap<>();
            later.forEach(e -> map.put(e.getKey(), e.getValue()));
            return map;
        }
    }
}
