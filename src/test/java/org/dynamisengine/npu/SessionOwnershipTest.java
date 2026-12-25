package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.dynamisengine.npu.internal.Json;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Review finding R4 through the Java API, against the test-hook library (synthetic models; no
 * Core AI model is loaded). A session has one owner at a time: an operation from another thread
 * while one is in progress is refused with BUSY, never interleaved. Hook points hold a native
 * read at a known point so that each interleaving the review describes is forced, not hoped for.
 */
@Tag("test-hooks")
class SessionOwnershipTest {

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

    /** Coordinate-coded float32 values: element i holds base + i. */
    private static Tensor coded(long rows, long cols, float base) {
        float[] values = new float[(int) (rows * cols)];
        for (int i = 0; i < values.length; i++) {
            values[i] = base + i;
        }
        return Tensor.ofFloat32(new long[] {rows, cols}, values);
    }

    private static NpuException.Code codeOf(Runnable call) {
        try {
            call.run();
            return NpuException.Code.OK;
        } catch (NpuException e) {
            return e.code();
        }
    }

    @SuppressWarnings("unchecked")
    private static long report(NpuSession session, String... path) {
        Object node = Json.parseObject(session.reportJson());
        for (String key : path) {
            node = ((Map<String, Object>) node).get(key);
        }
        return node == null ? -1 : ((Number) node).longValue();
    }

    private static <T> Future<T> async(java.util.concurrent.Callable<T> call) {
        return Executors.newVirtualThreadPerTaskExecutor().submit(call);
    }

    @Test
    void outputDescriptorAndBytesComeFromOneResult() throws Exception {
        try (NpuModel model = TestHooks.model(0, -1, -1); NpuSession session = model.openSession("main")) {
            Tensor x1 = coded(2, 4, 1f);
            Tensor x2 = coded(4, 2, 101f);   // same byte count, different shape and values
            session.run(Map.of("x", x1));
            TestHooks.arm(TestHooks.READ_OUTPUT_BEGIN);
            try {
                Future<Tensor> reader = async(() -> session.output("y"));
                // output() has read the descriptor and is inside the native read, before its snapshot.
                assertThat(TestHooks.awaitParked(TestHooks.READ_OUTPUT_BEGIN, 5000)).isTrue();
                assertThat(codeOf(() -> session.run(Map.of("x", x2))))
                        .as("a run from another thread while output() owns the session").isEqualTo(NpuException.Code.BUSY);
                TestHooks.release(TestHooks.READ_OUTPUT_BEGIN);
                Tensor y = reader.get(WAIT.toSeconds(), TimeUnit.SECONDS);
                assertThat(y.shape()).as("shape from result 1").containsExactly(2, 4);
                assertThat(y.bytes()).as("bytes from result 1, not result 2").isEqualTo(x1.bytes());
            } finally {
                TestHooks.release(TestHooks.READ_OUTPUT_BEGIN);
            }
            assertThat(report(session, "result_serial")).as("the refused run published nothing").isEqualTo(1);
            assertThat(session.run(Map.of("x", x2)).get("y")).isEqualTo(x2);
        }
    }

    @Test
    void anOldCopyIsNeverChargedToANewerResult() throws Exception {
        try (NpuModel model = TestHooks.model(0, -1, -1); NpuSession session = model.openSession("main")) {
            Tensor x1 = coded(2, 4, 1f);
            session.setInput("x", x1);
            session.submit();
            session.await();
            TestHooks.arm(TestHooks.READ_OUTPUT_BEFORE_ACCOUNT);
            try {
                Future<Tensor> reader = async(() -> session.output("y"));
                assertThat(TestHooks.awaitParked(TestHooks.READ_OUTPUT_BEFORE_ACCOUNT, 5000)).isTrue();
                assertThat(codeOf(() -> session.run(Map.of("x", coded(4, 2, 101f)))))
                        .as("a run between the copy and its accounting").isEqualTo(NpuException.Code.BUSY);
                TestHooks.release(TestHooks.READ_OUTPUT_BEFORE_ACCOUNT);
                assertThat(reader.get(WAIT.toSeconds(), TimeUnit.SECONDS)).isEqualTo(x1);
            } finally {
                TestHooks.release(TestHooks.READ_OUTPUT_BEFORE_ACCOUNT);
            }
            assertThat(report(session, "outputs", "y", "copies")).as("the copy is charged to result 1").isEqualTo(1);
            assertThat(report(session, "copies_of_replaced_results")).isZero();
            assertThat(report(session, "result_serial")).isEqualTo(1);
        }
    }

    @Test
    void aRunIsRefusedWhileAnotherThreadsRunIsSettingInputs() throws Exception {
        try (NpuModel model = TestHooks.model(0, -1, -1); NpuSession session = model.openSession("main")) {
            Tensor mine = coded(2, 4, 1f);
            Tensor theirs = coded(2, 4, 501f);
            TestHooks.arm(TestHooks.SET_INPUT_BEFORE_WRITE);
            try {
                Future<Map<String, Tensor>> first = async(() -> session.run(Map.of("x", mine)));
                assertThat(TestHooks.awaitParked(TestHooks.SET_INPUT_BEFORE_WRITE, 5000)).isTrue();
                assertThat(codeOf(() -> session.run(Map.of("x", theirs))))
                        .as("a second compound run cannot interleave with the first").isEqualTo(NpuException.Code.BUSY);
                TestHooks.release(TestHooks.SET_INPUT_BEFORE_WRITE);
                assertThat(first.get(WAIT.toSeconds(), TimeUnit.SECONDS).get("y")).isEqualTo(mine);
            } finally {
                TestHooks.release(TestHooks.SET_INPUT_BEFORE_WRITE);
            }
        }
    }

    @Test
    void concurrentRunsNeverMixInputs() throws Exception {
        try (NpuModel model = TestHooks.model(0, -1, -1); NpuSession session = model.openSession("main")) {
            int threads = 4;
            int runs = 300;
            AtomicInteger ok = new AtomicInteger();
            AtomicInteger busy = new AtomicInteger();
            AtomicInteger mixed = new AtomicInteger();
            AtomicInteger other = new AtomicInteger();
            CyclicBarrier start = new CyclicBarrier(threads);
            try (ExecutorService pool = Executors.newFixedThreadPool(threads)) {
                List<Future<?>> futures = new ArrayList<>();
                for (int t = 0; t < threads; t++) {
                    Tensor own = coded(2, 4, 1000f * (t + 1));
                    futures.add(pool.submit(() -> {
                        start.await(5, TimeUnit.SECONDS);
                        for (int i = 0; i < runs; i++) {
                            try {
                                Tensor y = session.run(Map.of("x", own)).get("y");
                                (y.equals(own) ? ok : mixed).incrementAndGet();
                            } catch (NpuException e) {
                                (e.code() == NpuException.Code.BUSY ? busy : other).incrementAndGet();
                            }
                        }
                        return null;
                    }));
                }
                for (Future<?> f : futures) {
                    f.get(60, TimeUnit.SECONDS);
                }
            }
            System.out.printf("r4 concurrent runs: ok=%d busy=%d mixed=%d other=%d%n", ok.get(), busy.get(), mixed.get(),
                    other.get());
            assertThat(mixed.get()).as("runs that returned another thread's data").isZero();
            assertThat(other.get()).as("outcomes other than a run's own result or BUSY").isZero();
            assertThat(ok.get()).isPositive();
            assertThat(report(session, "result_serial")).as("every successful run published one result").isEqualTo(ok.get());
        }
    }

    @Test
    void independentSessionsProgressWhileOneIsOwned() throws Exception {
        try (NpuModel model = TestHooks.model(0, -1, -1)) {
            NpuSession owned = model.openSession("main");
            NpuSession free = model.openSession("main");
            Tensor x1 = coded(2, 4, 1f);
            Tensor x2 = coded(4, 2, 7f);
            owned.run(Map.of("x", x1));
            TestHooks.arm(TestHooks.READ_OUTPUT_BEGIN);
            try {
                Future<Tensor> reader = async(() -> owned.output("y"));
                assertThat(TestHooks.awaitParked(TestHooks.READ_OUTPUT_BEGIN, 5000)).isTrue();
                assertThat(free.run(Map.of("x", x2)).get("y")).as("another session is unaffected").isEqualTo(x2);
                free.close();
                assertThat(codeOf(owned::close)).as("close stays timely: BUSY, not blocked").isEqualTo(NpuException.Code.BUSY);
                TestHooks.release(TestHooks.READ_OUTPUT_BEGIN);
                assertThat(reader.get(WAIT.toSeconds(), TimeUnit.SECONDS)).isEqualTo(x1);
            } finally {
                TestHooks.release(TestHooks.READ_OUTPUT_BEGIN);
            }
            owned.close();
            owned.close();
        }
    }

    @Test
    void aSecondWaiterIsBusyAndATimedOutAwaitReleasesOwnership() throws Exception {
        try (NpuModel model = TestHooks.model(0, -1, -1); NpuSession session = model.openSession("main")) {
            Tensor x = coded(2, 4, 3f);
            session.setInput("x", x);
            TestHooks.arm(TestHooks.RUN_BEGIN);
            try {
                session.submit();
                assertThat(TestHooks.awaitParked(TestHooks.RUN_BEGIN, 5000)).isTrue();
                assertThat(session.await(Duration.ofMillis(20))).as("timed out, still pending").isFalse();
                assertThat(async(() -> session.await(Duration.ofMillis(20))).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                        .as("the timed-out await released ownership: another thread may wait").isFalse();
                Future<Boolean> waiter = async(() -> session.await(null));
                long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
                while (TestHooks.census()[1] == 0 && System.nanoTime() < deadline) {
                    Thread.onSpinWait();
                }
                assertThat(codeOf(() -> session.await(Duration.ofMillis(10)))).isEqualTo(NpuException.Code.BUSY);
                assertThat(codeOf(() -> session.output("y"))).isEqualTo(NpuException.Code.BUSY);
                assertThat(codeOf(session::close)).isEqualTo(NpuException.Code.BUSY);
                TestHooks.release(TestHooks.RUN_BEGIN);
                assertThat(waiter.get(WAIT.toSeconds(), TimeUnit.SECONDS)).isTrue();
            } finally {
                TestHooks.release(TestHooks.RUN_BEGIN);
            }
            assertThat(session.output("y")).isEqualTo(x);
        }
    }

    @Test
    void ownershipIsReturnedAfterFailures() throws Exception {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_FAIL_RUN, -1, -1);
             NpuSession session = model.openSession("main")) {
            assertThat(codeOf(() -> session.run(Map.of("x", coded(2, 4, 1f))))).isEqualTo(NpuException.Code.EXECUTION_FAILED);
            assertThat(codeOf(() -> session.output("nope"))).isEqualTo(NpuException.Code.NOT_FOUND);
            assertThat(async(() -> codeOf(() -> session.setInput("x", coded(2, 4, 1f)))).get(WAIT.toSeconds(), TimeUnit.SECONDS))
                    .as("another thread can use the session after failed operations").isEqualTo(NpuException.Code.OK);
        }
    }
}
