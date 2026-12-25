package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** N0 step 4: creation and release, independent sessions, busy close and resource recovery. */
@Tag("model-call")
class LifecycleTest {

    @BeforeAll
    static void bridge() {
        Fixture.assumeBridge();
    }

    @Test
    void repeatedCreateAndRelease() {
        int[] expected = Fixture.topReference();
        for (int i = 0; i < 100; i++) {
            try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
                 NpuSession session = model.openSession("main")) {
                assertThat(session.run(Map.of("x", Fixture.x())).get("top").toIntArray()).containsExactly(expected);
            }
        }
    }

    @Test
    void busyCloseIsRefusedUntilTheRunIsObserved() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY)) {
            NpuSession session = model.openSession("main");
            session.setInput("x", Fixture.x());
            session.submit();
            assertThatThrownBy(session::close).isInstanceOfSatisfying(NpuException.class,
                    e -> assertThat(e.code()).isEqualTo(NpuException.Code.BUSY));
            assertThatThrownBy(session::submit).isInstanceOfSatisfying(NpuException.class,
                    e -> assertThat(e.code()).isEqualTo(NpuException.Code.BUSY));
            assertThat(session.isClosed()).isFalse();
            assertThat(session.await(Duration.ofSeconds(30))).isTrue();
            session.close();
            assertThat(session.isClosed()).isTrue();
        }
    }

    @Test
    void modelCloseIsRefusedWhileSessionsAreOpen() {
        NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
        NpuSession session = model.openSession("main");
        assertThatThrownBy(model::close).isInstanceOfSatisfying(NpuException.class,
                e -> assertThat(e.code()).isEqualTo(NpuException.Code.BUSY));
        assertThat(model.isClosed()).isFalse();
        session.close();
        model.close();
        assertThat(model.isClosed()).isTrue();
    }

    @Test
    void closeIsIdempotentAndUseAfterCloseFailsCleanly() {
        NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
        NpuSession session = model.openSession("main");
        session.close();
        session.close();
        assertThatThrownBy(() -> session.setInput("x", Fixture.x())).isInstanceOfSatisfying(NpuException.class,
                e -> assertThat(e.code()).isEqualTo(NpuException.Code.CLOSED));
        model.close();
        model.close();
        assertThatThrownBy(() -> model.openSession("main")).isInstanceOfSatisfying(NpuException.class,
                e -> assertThat(e.code()).isEqualTo(NpuException.Code.CLOSED));
    }

    @Test
    void independentSessionsDoNotShareInputsOrResults() {
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession a = model.openSession("main");
             NpuSession b = model.openSession("main")) {
            float[] zeros = new float[16 * 64];
            a.setInput("x", Fixture.x());
            b.setInput("x", Tensor.ofFloat32(Fixture.X_SHAPE, zeros));
            a.submit();
            b.submit();
            a.await();
            b.await();
            assertThat(a.output("top").toIntArray()).containsExactly(Fixture.topReference());
            assertThat(b.output("y")).isNotEqualTo(a.output("y"));
        }
    }

    @Test
    void concurrentSessionsAcrossThreadsAgree() throws Exception {
        byte[] expected;
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             NpuSession session = model.openSession("main")) {
            expected = session.run(Map.of("x", Fixture.x())).get("y").bytes();
        }
        try (NpuModel model = NpuRuntime.load(Fixture.asset(), ComputePolicy.CPU_ONLY);
             ExecutorService pool = Executors.newFixedThreadPool(8)) {
            List<Future<byte[]>> results = new ArrayList<>();
            for (int i = 0; i < 32; i++) {
                results.add(pool.submit(() -> {
                    try (NpuSession session = model.openSession("main")) {
                        return session.run(Map.of("x", Fixture.x())).get("y").bytes();
                    }
                }));
            }
            for (Future<byte[]> result : results) {
                assertThat(result.get()).isEqualTo(expected);
            }
        }
    }
}
