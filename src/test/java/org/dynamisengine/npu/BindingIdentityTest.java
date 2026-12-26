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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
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
 * N2 corrections, finding A: a binding name is resolved exactly, for its direction, before anything
 * is staged and before any native call, on every route (both {@code setInput} overloads,
 * {@code output}, {@code readOutput} and {@code run}). For each refused request the test checks:
 * the typed error; no transfer downcall and no native write or run; the bindings and the result
 * generation unchanged; destination sentinels intact; and no successful accounting under the given
 * name or the declared one. A valid request on the same session then succeeds. The cases are
 * U+0000 at the start, middle and end; an unknown suffix without U+0000; case and normalization
 * variants; the other direction's name; an unpaired surrogate; and valid ASCII and non-ASCII names.
 * Rows are written to target/n2-evidence/n2c-binding-identity.tsv.
 */
@Tag("test-hooks")
class BindingIdentityTest {

    static final ScalarType F32 = ScalarType.FLOAT32;
    static final long[] SHAPE = {2, 3};
    static final int DENSE = 24;
    /** "café" precomposed (NFC); its decomposed form (NFD) is a different name. */
    static final String CAFE = "caf\u00e9";
    static final String SPEC = spec(
            List.of(binding("x", F32, SHAPE, new long[] {4, 1}, null), binding(CAFE, F32, SHAPE, null, null)),
            List.of(binding("y", F32, SHAPE, new long[] {1, 2}, "x"), binding("\u03a9", F32, SHAPE, null, CAFE)));
    static final byte SENTINEL = (byte) 0x5C;
    static final List<String> ROWS = new ArrayList<>();

    /** A name case: the name tried, and the outcome expected for inputs and for outputs. */
    record Case(String id, String name, String asInput, String asOutput) {
    }

    static final List<Case> CASES = List.of(
            new Case("nul-start", "\0x", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("nul-middle", "x\0evil", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("nul-middle-output", "y\0evil", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("nul-end", "x\0", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("nul-end-output", "y\0", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("nul-only", "\0", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("suffix", "xevil", "NOT_FOUND", "NOT_FOUND"),
            new Case("suffix-output", "yevil", "NOT_FOUND", "NOT_FOUND"),
            new Case("case-x", "X", "NOT_FOUND", "NOT_FOUND"),
            new Case("case-y", "Y", "NOT_FOUND", "NOT_FOUND"),
            new Case("case-cafe", "CAF\u00c9", "NOT_FOUND", "NOT_FOUND"),
            new Case("nfd-cafe", "cafe\u0301", "NOT_FOUND", "NOT_FOUND"),
            new Case("case-omega", "\u03c9", "NOT_FOUND", "NOT_FOUND"),
            new Case("padded", " x", "NOT_FOUND", "NOT_FOUND"),
            new Case("trailing-space", "y ", "NOT_FOUND", "NOT_FOUND"),
            new Case("empty", "", "NOT_FOUND", "NOT_FOUND"),
            new Case("lone-high-surrogate", "x\ud800", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("lone-low-surrogate", "\udc00y", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("reversed-pair", "\udc00\ud800", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
            new Case("supplementary", "x\ud83d\ude00", "NOT_FOUND", "NOT_FOUND"),
            new Case("valid-x", "x", "OK", "NOT_FOUND"),
            new Case("valid-cafe", CAFE, "OK", "NOT_FOUND"),
            new Case("valid-y", "y", "NOT_FOUND", "OK"),
            new Case("valid-omega", "\u03a9", "NOT_FOUND", "OK"));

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
    static void writeRows() {
        synchronized (ROWS) {
            if (!ROWS.isEmpty()) {
                List<String> lines = new ArrayList<>();
                lines.add("route\tcase\tname\texpected\tactual\tdowncalls {set_input, descriptor, read}\tnative {writes, runs}"
                        + "\tbindings\tresult_serial\tsentinels\tledger (given name; declared names)\trecovered");
                lines.addAll(ROWS);
                TransportFixtures.evidence("n2c-binding-identity.tsv", lines);
                ROWS.clear();
            }
        }
    }

    static String shown(String name) {
        return FindingReproductionTest.shown(name);
    }

    static String outcome(Runnable call) {
        try {
            call.run();
            return "OK";
        } catch (NpuException e) {
            return e.code().name();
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

    /**
     * Every ledger entry of {@code names} except its refusal count, as text: a refused request may
     * add one refusal, attributed to the name given (which may be declared in the other direction),
     * and must change nothing else.
     */
    static String ledger(TransferLedger ledger, List<String> names) {
        StringBuilder b = new StringBuilder();
        for (String name : names) {
            for (Direction d : Direction.values()) {
                for (Route r : Route.values()) {
                    Entry e = ledger.entry(name, d, r);
                    b.append(new Entry(e.binding(), d, r, 0, e.attempts(), e.completed(), e.logicalBytes(),
                            e.accessibleExtentBytes(), e.stagingBytesAllocated(), e.temporaryBytesAllocated(),
                            e.javaBytesCopied(), e.heapBytesAllocated(), e.bridgeBytesCopied(), e.partialBytesCopied(),
                            e.interruptedCopies())).append(';');
                }
            }
        }
        return b.toString();
    }

    /** Refusals recorded under {@code name}, all directions and routes. */
    static long refusals(TransferLedger ledger, String name) {
        long n = 0;
        for (Direction d : Direction.values()) {
            for (Route r : Route.values()) {
                n += ledger.entry(name, d, r).refused();
            }
        }
        return n;
    }

    static boolean nothingSucceeded(TransferLedger ledger, String name) {
        for (Direction d : Direction.values()) {
            for (Route r : Route.values()) {
                Entry e = ledger.entry(name, d, r);
                if (e.attempts() != 0 || e.completed() != 0 || e.javaBytesCopied() != 0 || e.stagingBytesAllocated() != 0
                        || e.temporaryBytesAllocated() != 0 || e.heapBytesAllocated() != 0 || e.bridgeBytesCopied() != 0
                        || e.partialBytesCopied() != 0 || e.interruptedCopies() != 0) {
                    return false;
                }
            }
        }
        return true;
    }

    /** One route under test: the action for a name, and whether it is an input route. */
    interface Action {
        void apply(NpuSession session, String name, MemorySegment destination, byte[] value);
    }

    static final byte[] A = coded(F32, SHAPE, 0x11);
    static final byte[] B = coded(F32, SHAPE, 0x22);
    static final byte[] C = coded(F32, SHAPE, 0x33);
    static final byte[] D = coded(F32, SHAPE, 0x44);

    static void installAndRun(NpuSession session) {
        session.setInput("x", Tensor.of(F32, SHAPE, A));
        session.setInput(CAFE, Tensor.of(F32, SHAPE, B));
        session.submit();
        session.await();
    }

    static void checkRoute(String route, boolean input, Action action) {
        List<String> wrong = new ArrayList<>();
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            installAndRun(session);
            List<String> declared = List.of("x", CAFE, "y", "\u03a9");
            for (Case c : CASES) {
                String expected = input ? c.asInput() : c.asOutput();
                MemorySegment destination = arena.allocate(DENSE, 16);
                destination.fill(SENTINEL);
                long[] calls = NativeBridge.get().transferCalls();
                long[] counters = TestHooks.transportCounters(model);
                long serial = resultSerial(session);
                List<String> watched = declared.contains(c.name()) ? declared
                        : java.util.stream.Stream.concat(declared.stream(), java.util.stream.Stream.of(c.name())).toList();
                String ledgerBefore = ledger(session.transferLedger(), watched);
                long refusalsBefore = 0;
                for (String n : declared) {
                    refusalsBefore += refusals(session.transferLedger(), n);
                }
                long givenRefusalsBefore = refusals(session.transferLedger(), c.name());
                boolean givenWasClean = declared.contains(c.name()) || nothingSucceeded(session.transferLedger(), c.name());
                String actual = outcome(() -> action.apply(session, c.name(), destination, C));
                long[] made = minus(NativeBridge.get().transferCalls(), calls);
                long[] nativeMade = minus(TestHooks.transportCounters(model), counters);
                byte[] x = TestHooks.inputLogical(session, "x", DENSE);
                byte[] cafe = TestHooks.inputLogical(session, CAFE, DENSE);
                boolean bindings = Arrays.equals(x, A) && Arrays.equals(cafe, B);
                long serialAfter = resultSerial(session);
                boolean sentinels = true;
                for (byte v : destination.toArray(ValueLayout.JAVA_BYTE)) {
                    sentinels &= v == SENTINEL;
                }
                boolean refused = !actual.equals("OK");
                boolean ledgerKept = ledger(session.transferLedger(), watched).equals(ledgerBefore);
                long refusalsAfter = 0;
                for (String n : declared) {
                    refusalsAfter += refusals(session.transferLedger(), n);
                }
                long givenRefusals = refusals(session.transferLedger(), c.name()) - givenRefusalsBefore;
                // A refusal counts once, under the given name only (run records none: it refuses before any transfer).
                boolean attribution = givenRefusals == (route.startsWith("run") ? 0 : 1)
                        && refusalsAfter - refusalsBefore == (declared.contains(c.name()) ? givenRefusals : 0);
                boolean givenClean = declared.contains(c.name()) || nothingSucceeded(session.transferLedger(), c.name());
                String recovered = "-";
                if (refused) {
                    // The next valid request of this route succeeds, and the session still produces A and B.
                    recovered = outcome(() -> action.apply(session, input ? "x" : "y", destination, A));
                }
                String line = route + "\t" + c.id() + "\t" + shown(c.name()) + "\t" + expected + "\t" + actual + "\t"
                        + Arrays.toString(made) + "\t" + Arrays.toString(nativeMade) + "\t"
                        + (refused ? (bindings ? "unchanged" : "CHANGED") : "set as requested") + "\t" + serial + "->" + serialAfter + "\t"
                        + (refused ? (sentinels ? "intact" : "WRITTEN") : "-") + "\t"
                        + (refused ? (ledgerKept && givenClean && givenWasClean ? "no success under either" : "CHARGED")
                            + ", refusals +" + givenRefusals + (attribution ? " (given name)" : " MISATTRIBUTED") : "-")
                        + "\t" + recovered;
                synchronized (ROWS) {
                    ROWS.add(line);
                }
                if (!actual.equals(expected)) {
                    wrong.add(line);
                    continue;
                }
                if (refused) {
                    boolean ok = Arrays.stream(made).allMatch(v -> v == 0) && nativeMade[0] == 0 && nativeMade[1] == 0
                            && bindings && serialAfter == serial && sentinels && ledgerKept && givenClean
                            && givenWasClean && attribution && recovered.equals("OK");
                    if (!ok) {
                        wrong.add(line);
                    }
                }
                // Back to the known state for the next case (a valid case may have changed an input).
                installAndRun(session);
            }
        }
        assertThat(wrong).as(route + ": rows that differ from the rule (header in n2c-binding-identity.tsv)").isEmpty();
    }

    @Test
    void setInputTensorResolvesNamesExactly() {
        checkRoute("setInput(String, Tensor)", true,
                (s, name, d, value) -> s.setInput(name, Tensor.of(F32, SHAPE, value)));
    }

    @Test
    void setInputViewResolvesNamesExactly() {
        checkRoute("setInput(String, TensorView)", true, (s, name, d, value) -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment src = arena.allocate(DENSE, 16);
                MemorySegment.copy(value, 0, src, ValueLayout.JAVA_BYTE, 0, value.length);
                s.setInput(name, TensorView.rowMajor(src, F32, SHAPE));
            }
        });
    }

    @Test
    void outputResolvesNamesExactly() {
        checkRoute("output(String)", false, (s, name, d, value) -> s.output(name));
    }

    @Test
    void readOutputResolvesNamesExactly() {
        checkRoute("readOutput(String, TensorView)", false,
                (s, name, d, value) -> s.readOutput(name, TensorView.rowMajor(d, F32, SHAPE)));
    }

    /** run: every declared input valid, plus the case's name; a valid case replaces that input. */
    @Test
    void runResolvesNamesExactly() {
        checkRoute("run(Map)", true, (s, name, d, value) -> {
            Map<String, Tensor> request = new LinkedHashMap<>();
            request.put("x", Tensor.of(F32, SHAPE, A));
            request.put(CAFE, Tensor.of(F32, SHAPE, B));
            request.put(name, Tensor.of(F32, SHAPE, value));
            s.run(request);
        });
    }

    /** The valid outputs carry what was installed, under exact names, including non-ASCII ones. */
    @Test
    void validNamesKeepTheirIdentity() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main")) {
            assertThat(session.signature().inputs().stream().map(TensorSpec::name)).containsExactly("x", CAFE);
            assertThat(session.signature().outputs().stream().map(TensorSpec::name)).containsExactly("y", "\u03a9");
            session.setInput("x", Tensor.of(F32, SHAPE, C));
            session.setInput(CAFE, Tensor.of(F32, SHAPE, D));
            session.submit();
            session.await();
            assertThat(session.output("y").bytes()).isEqualTo(C);
            assertThat(session.output("\u03a9").bytes()).isEqualTo(D);
        }
    }

    /**
     * Function selection is exact as well: a function name is looked up in the imported signatures,
     * in Java, before any native call, so a name with an embedded U+0000 or another case matches
     * nothing (NOT_FOUND) and no session is opened.
     */
    @Test
    void functionSelectionIsExact() {
        try (NpuModel model = TestHooks.transportModel(SPEC)) {
            assertThat(model.functionNames()).containsExactly("main");
            for (String name : List.of("main\0", "main\0evil", "\0main", "Main", "main ", "mai", "main\ud800")) {
                long[] census = TestHooks.census();
                String got = outcome(() -> model.openSession(name).close());
                synchronized (ROWS) {
                    ROWS.add("openSession(String)\tfunction\t" + shown(name) + "\tNOT_FOUND\t" + got
                            + "\t-\t-\t-\t-\t-\t-\t-");
                }
                assertThat(got).as(shown(name)).isEqualTo("NOT_FOUND");
                assertThat(TestHooks.census()).as("no session opened for " + shown(name)).containsExactly(census);
            }
            try (NpuSession session = model.openSession("main")) {
                assertThat(session.signature().name()).isEqualTo("main");
            }
        }
    }

    /** A refusal is attributed to the exact name given, distinct from every declared name. */
    @Test
    void refusalsAreAttributedToTheGivenName() {
        try (NpuModel model = TestHooks.transportModel(SPEC); NpuSession session = model.openSession("main")) {
            installAndRun(session);
            String bad = "x\0evil";
            assertThat(outcome(() -> session.setInput(bad, Tensor.of(F32, SHAPE, C)))).isEqualTo("INVALID_ARGUMENT");
            assertThat(outcome(() -> session.output("y\0"))).isEqualTo("INVALID_ARGUMENT");
            Entry in = session.transferLedger().entry(bad, Direction.INPUT, Route.TENSOR);
            Entry out = session.transferLedger().entry("y\0", Direction.OUTPUT, Route.TENSOR);
            assertThat(in.refused()).isEqualTo(1);
            assertThat(out.refused()).isEqualTo(1);
            assertThat(session.transferLedger().entry("x", Direction.INPUT, Route.TENSOR).refused()).isZero();
            assertThat(session.transferLedger().entry("y", Direction.OUTPUT, Route.TENSOR).refused()).isZero();
            synchronized (ROWS) {
                ROWS.add("ledger attribution\t-\t" + shown(bad) + " and y\\0\trefused 1 under each given name\trefused "
                        + in.refused() + " and " + out.refused() + ", attempts " + in.attempts() + " and " + out.attempts()
                        + "\t-\t-\t-\t-\t-\tnone under x or y\t-");
            }
        }
    }
}
