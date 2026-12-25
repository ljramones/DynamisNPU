package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * N2 carryover 2: the high-level complete-request guarantee versus the low-level sequence, after a
 * partial native write failure. A synthetic model with inputs x and w computes y = x + w. A one-shot
 * native refusal of w's write makes a run fail after x was written.
 *
 * <ul>
 *   <li>High level: {@link NpuSession#run} submits nothing after the failure, and the next run
 *       consumes exactly its own request.
 *   <li>Low level: a caller that, after the failure, sets only some inputs and submits gets a run
 *       on a stale binding (w from before the failure). This is the documented hazard, shown here
 *       on purpose: a low-level caller must set every input again.
 *   <li>Low level, done right: setting every input again gives exactly the new request, through
 *       both {@link Tensor} and {@link TensorView} inputs.
 * </ul>
 */
@Tag("test-hooks")
class LowLevelRebindTest {

    static final long[] SHAPE = {2, 3};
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
        TransportFixtures.evidence("n2-carryover2-rebind.tsv", EVIDENCE);
        EVIDENCE.clear();
    }

    static Tensor filled(float v) {
        float[] values = new float[6];
        java.util.Arrays.fill(values, v);
        return Tensor.ofFloat32(SHAPE, values);
    }

    static float only(Tensor t) {
        float[] values = t.toFloatArray();
        for (float v : values) {
            assertThat(v).isEqualTo(values[0]);
        }
        return values[0];
    }

    /** First run x=1, w=10; then a run x=2, w=20 whose w write the bridge refuses. Returns the runs counter. */
    static long failPartWay(NpuModel model, NpuSession session) {
        assertThat(only(session.run(Map.of("x", filled(1), "w", filled(10))).get("y"))).isEqualTo(11f);
        long runs = TestHooks.counters(model)[1];
        TestHooks.failNextInputWrite(model, "w");
        NpuException e = org.junit.jupiter.api.Assertions.assertThrows(NpuException.class,
                () -> session.run(Map.of("x", filled(2), "w", filled(20))));
        assertThat(e.code()).isEqualTo(NpuException.Code.UNSUPPORTED);
        assertThat(TestHooks.counters(model)[1]).as("the failed run submitted nothing").isEqualTo(runs);
        return runs;
    }

    @Test
    void highLevelRunNeverConsumesAStaleBinding() {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 3); NpuSession session = model.openSession("main")) {
            long runs = failPartWay(model, session);
            float y = only(session.run(Map.of("x", filled(3), "w", filled(30))).get("y"));
            EVIDENCE.add("high level\tafter the failure run(x=3, w=30)\ty=" + y + "\truns " + runs + "->"
                    + TestHooks.counters(model)[1]);
            assertThat(y).as("exactly the new request").isEqualTo(33f);
            assertThat(TestHooks.counters(model)[1]).isEqualTo(runs + 1);
        }
    }

    @Test
    void lowLevelCallerThatDoesNotRebindEveryInputRunsOnAStaleBinding() {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 3); NpuSession session = model.openSession("main")) {
            failPartWay(model, session);
            // x=2 was written by the failed run; w still holds 10 from the first run.
            session.setInput("x", filled(4));
            session.submit();
            session.await();
            float y = only(session.output("y"));
            EVIDENCE.add("low level, partial rebind\tsetInput(x=4) only, submit\ty=" + y
                    + " (4 + the stale w=10 from before the failure)");
            assertThat(y).as("the stale w=10 was consumed: the documented low-level hazard").isEqualTo(14f);
        }
    }

    @Test
    void lowLevelCallerThatRebindsEveryInputGetsExactlyItsRequest() {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_TWO_INPUTS, 2, 3); NpuSession session = model.openSession("main");
             Arena arena = Arena.ofConfined()) {
            failPartWay(model, session);
            session.setInput("x", filled(5));
            MemorySegment w = arena.allocate(24, 16);
            for (int i = 0; i < 6; i++) {
                w.setAtIndex(ValueLayout.JAVA_FLOAT, i, 50f);
            }
            session.setInput("w", TensorView.rowMajor(w, ScalarType.FLOAT32, SHAPE));
            session.submit();
            session.await();
            float y = only(session.output("y"));
            EVIDENCE.add("low level, full rebind\tsetInput(x=5 Tensor), setInput(w=50 TensorView), submit\ty=" + y);
            assertThat(y).isEqualTo(55f);
        }
    }
}
