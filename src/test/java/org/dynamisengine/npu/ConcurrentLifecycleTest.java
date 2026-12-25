package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * F1 and F4 through the Java API, against the test-hook library (synthetic models; no Core AI
 * model is loaded). Hook points hold a native call at a known point, so each race is
 * deterministic. Every scenario ends with no native handle or lease left.
 */
@Tag("test-hooks")
class ConcurrentLifecycleTest {

    private static final Tensor X = Tensor.ofFloat32(new long[] {1, 2, 3}, new float[] {1.5f, -2f, 3.25f, 0f, 7f, -0.5f});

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

    private static NpuException.Code codeOf(Runnable call) {
        try {
            call.run();
            return NpuException.Code.OK;
        } catch (NpuException e) {
            return e.code();
        }
    }

    private static void assertRoundTrip(NpuSession session) {
        Map<String, Tensor> out = session.run(Map.of("x", X));
        assertThat(out.get("y").bytes()).isEqualTo(X.bytes());
    }

    @Test
    void f1TwoSessionsRepeatedCloseAndRefusedModelRelease() {
        NpuModel model = TestHooks.model(0, 1, 2, 3);
        NpuSession a = model.openSession("main");
        NpuSession b = model.openSession("main");
        a.close();
        a.close();   // idempotent: no second native release
        assertThat(codeOf(model::close)).isEqualTo(NpuException.Code.BUSY);
        assertThat(model.isClosed()).isFalse();
        assertRoundTrip(b);
        assertThat(codeOf(() -> a.submit())).isEqualTo(NpuException.Code.CLOSED);
        b.close();
        model.close();
        model.close();
        assertThat(codeOf(() -> model.openSession("main"))).isEqualTo(NpuException.Code.CLOSED);
    }

    @Test
    void f1ConcurrentDuplicateCloseReleasesExactlyOnce() throws Exception {
        for (int round = 0; round < 200; round++) {
            NpuModel model = TestHooks.model(0, 1, 2, 3);
            NpuSession a = model.openSession("main");
            NpuSession b = model.openSession("main");
            int threads = 6;
            CyclicBarrier start = new CyclicBarrier(threads);
            List<CompletableFuture<NpuException.Code>> closes = new ArrayList<>();
            for (int t = 0; t < threads; t++) {
                closes.add(CompletableFuture.supplyAsync(() -> {
                    try {
                        start.await(5, TimeUnit.SECONDS);
                    } catch (Exception e) {
                        throw new IllegalStateException(e);
                    }
                    return codeOf(a::close);
                }));
            }
            for (CompletableFuture<NpuException.Code> c : closes) {
                // Closers queue: one releases, the others then find it released. All return
                // normally, as the documented idempotent close requires.
                assertThat(c.get(10, TimeUnit.SECONDS)).isEqualTo(NpuException.Code.OK);
            }
            assertThat(a.isClosed()).isTrue();
            assertThat(codeOf(model::close)).isEqualTo(NpuException.Code.BUSY);
            assertRoundTrip(b);
            b.close();
            model.close();
        }
    }

    @Test
    void f4CloseDuringAnInFlightCallIsBusyAndTheCallCompletes() throws Exception {
        try (NpuModel model = TestHooks.model(0, 1, 2, 3)) {
            NpuSession session = model.openSession("main");
            TestHooks.arm(TestHooks.SET_INPUT_BEFORE_WRITE);
            Future<NpuException.Code> setInput = Executors.newVirtualThreadPerTaskExecutor()
                    .submit(() -> codeOf(() -> session.setInput("x", X)));
            assertThat(TestHooks.awaitParked(TestHooks.SET_INPUT_BEFORE_WRITE, 5000)).isTrue();
            assertThat(codeOf(session::close)).isEqualTo(NpuException.Code.BUSY);
            assertThat(session.isClosed()).isFalse();
            TestHooks.release(TestHooks.SET_INPUT_BEFORE_WRITE);
            assertThat(setInput.get(10, TimeUnit.SECONDS)).isEqualTo(NpuException.Code.OK);
            session.submit();
            session.await();
            assertThat(session.output("y").bytes()).isEqualTo(X.bytes());
            session.close();
            assertThat(codeOf(() -> session.output("y"))).isEqualTo(NpuException.Code.CLOSED);
        }
    }

    @Test
    void f4BlockedAwaitHoldsTheSessionOpen() throws Exception {
        try (NpuModel model = TestHooks.model(0, 1, 2, 3)) {
            NpuSession session = model.openSession("main");
            session.setInput("x", X);
            TestHooks.arm(TestHooks.RUN_BEGIN);
            session.submit();
            assertThat(TestHooks.awaitParked(TestHooks.RUN_BEGIN, 5000)).isTrue();
            assertThat(session.await(Duration.ofMillis(20))).isFalse();
            Future<Boolean> waiter = Executors.newVirtualThreadPerTaskExecutor().submit(() -> session.await(null));
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
            while (TestHooks.census()[1] == 0 && System.nanoTime() < deadline) {
                Thread.onSpinWait();
            }
            assertThat(codeOf(session::close)).isEqualTo(NpuException.Code.BUSY);
            assertThat(codeOf(model::close)).isEqualTo(NpuException.Code.BUSY);
            TestHooks.release(TestHooks.RUN_BEGIN);
            assertThat(waiter.get(10, TimeUnit.SECONDS)).isTrue();
            assertThat(session.output("y").bytes()).isEqualTo(X.bytes());
            session.close();
        }
    }

    @Test
    void f4ModelCloseDuringSessionCreation() throws Exception {
        NpuModel model = TestHooks.model(0, 1, 2, 3);
        TestHooks.arm(TestHooks.SESSION_OPEN_BEFORE_REGISTER);
        Future<NpuSession> opening = Executors.newVirtualThreadPerTaskExecutor().submit(() -> model.openSession("main"));
        assertThat(TestHooks.awaitParked(TestHooks.SESSION_OPEN_BEFORE_REGISTER, 5000)).isTrue();
        assertThat(codeOf(model::close)).isEqualTo(NpuException.Code.BUSY);
        TestHooks.release(TestHooks.SESSION_OPEN_BEFORE_REGISTER);
        NpuSession session = opening.get(10, TimeUnit.SECONDS);
        assertThat(codeOf(model::close)).isEqualTo(NpuException.Code.BUSY);
        assertRoundTrip(session);
        session.close();
        model.close();
    }

    @Test
    void creationAndRunFailuresLeaveConsistentState() {
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_FAIL_SESSION_OPEN, 1, 2, 3)) {
            assertThat(codeOf(() -> model.openSession("main"))).isEqualTo(NpuException.Code.LOAD_FAILED);
            assertThat(codeOf(() -> model.openSession("nope"))).isEqualTo(NpuException.Code.NOT_FOUND);
        }
        try (NpuModel model = TestHooks.model(TestHooks.FLAG_FAIL_RUN, 1, 2, 3);
             NpuSession session = model.openSession("main")) {
            session.setInput("x", X);
            session.submit();
            assertThatThrownBy(session::await).isInstanceOfSatisfying(NpuException.class,
                    e -> assertThat(e.code()).isEqualTo(NpuException.Code.EXECUTION_FAILED));
            assertThat(codeOf(session::await)).isEqualTo(NpuException.Code.STATE);
        }
    }

    @Test
    void f4RandomizedCloseAgainstOperationsNeverReachesAReleasedHandle() throws Exception {
        ConcurrentHashMap<NpuException.Code, AtomicInteger> seen = new ConcurrentHashMap<>();
        AtomicInteger busyCloses = new AtomicInteger();
        for (int round = 0; round < 60; round++) {
            NpuModel model = TestHooks.model(0, 1, 2, 3);
            NpuSession session = model.openSession("main");
            int workers = 4;
            int closeAfter = (round % 12) * 25;   // vary where in the workers' stream the close lands
            AtomicInteger completed = new AtomicInteger();
            CyclicBarrier start = new CyclicBarrier(workers + 1);
            try (ExecutorService pool = Executors.newFixedThreadPool(workers + 1)) {
                List<Future<?>> futures = new ArrayList<>();
                for (int w = 0; w < workers; w++) {
                    futures.add(pool.submit(() -> {
                        start.await(5, TimeUnit.SECONDS);
                        for (int i = 0; i < 200; i++) {
                            NpuException.Code code = codeOf(() -> {
                                session.setInput("x", X);
                                session.reportJson();
                            });
                            seen.computeIfAbsent(code, k -> new AtomicInteger()).incrementAndGet();
                            // Each call completes, fails CLOSED, or is refused BUSY because another
                            // worker owns the session at that moment (R4). It never reaches a
                            // released handle and never sees a native STATE error.
                            assertThat(code).isIn(NpuException.Code.OK, NpuException.Code.CLOSED, NpuException.Code.BUSY);
                            if (code == NpuException.Code.CLOSED) {
                                return null;
                            }
                            completed.incrementAndGet();
                        }
                        return null;
                    }));
                }
                futures.add(pool.submit(() -> {
                    start.await(5, TimeUnit.SECONDS);
                    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
                    while (completed.get() < closeAfter && System.nanoTime() < deadline) {
                        Thread.onSpinWait();
                    }
                    while (!session.isClosed()) {
                        NpuException.Code code = codeOf(session::close);
                        assertThat(code).isIn(NpuException.Code.OK, NpuException.Code.BUSY);
                        if (code == NpuException.Code.BUSY) {
                            busyCloses.incrementAndGet();
                        }
                        Thread.onSpinWait();
                    }
                    return null;
                }));
                for (Future<?> f : futures) {
                    f.get(30, TimeUnit.SECONDS);
                }
            }
            assertThat(session.isClosed()).isTrue();
            assertThat(codeOf(() -> session.setInput("x", X))).isEqualTo(NpuException.Code.CLOSED);
            model.close();
        }
        System.out.println("f4 randomized: call outcomes " + seen + ", closes refused BUSY " + busyCloses);
        assertThat(seen).containsKeys(NpuException.Code.OK, NpuException.Code.CLOSED);
    }
}
