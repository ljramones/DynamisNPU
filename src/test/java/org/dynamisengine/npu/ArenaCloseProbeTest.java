package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.TreeMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/**
 * The JDK's own behaviour, recorded without this library (N2 corrections, finding B): one thread
 * copies 65,536 four-byte elements one at a time into a shared arena's segment while another
 * thread closes the arena at a random moment. The segment's memory belongs to a second arena the
 * test owns, so what the copy wrote is read afterwards without touching the closed segment. Per
 * trial: the copying thread's outcome, the elements it wrote against the elements it counted, and
 * whether its interrupt status was set afterwards. Nothing here asserts a count the JDK does not
 * promise; it asserts only that the copy stops with {@link IllegalStateException}, never writes
 * after the close, and leaves at most the one element it was accessing uncounted. Rows go to
 * target/n2-evidence/n2c-jdk-arena-close-probe.tsv.
 */
class ArenaCloseProbeTest {

    static final int N = 65_536;
    static final int TRIALS = 200;

    @Test
    void aSharedArenaClosedDuringElementCopiesStopsTheCopyAtAnElementBoundary() throws Exception {
        int ok = 0;
        int stopped = 0;
        int interruptedAfter = 0;
        int exact = 0;
        int oneShort = 0;
        List<String> wrong = new ArrayList<>();
        TreeMap<String, Integer> messages = new TreeMap<>();
        Random random = new Random(0x4A444B);
        long fullCopy;
        try (Arena owner = Arena.ofShared()) {
            MemorySegment backing = owner.allocate((long) N * 8, 16);
            // A warm-up long enough for the copy loop to be compiled, then the duration of one complete
            // copy (the fastest of the last runs), to spread the closes over it.
            long full = Long.MAX_VALUE;
            for (int w = 0; w < 400; w++) {
                try (Arena a = Arena.ofShared()) {
                    MemorySegment s = backing.reinterpret(a, null);
                    long t0 = System.nanoTime();
                    copy(s, new long[1]);
                    if (w >= 300) {
                        full = Math.min(full, System.nanoTime() - t0);
                    }
                }
            }
            fullCopy = full;
            for (int t = 0; t < TRIALS; t++) {
                backing.fill((byte) 0);
                Arena a = Arena.ofShared();
                MemorySegment s = backing.reinterpret(a, null);
                long delay = (long) (random.nextDouble() * full * 1.1);
                long[] counted = new long[1];
                AtomicReference<Throwable> failure = new AtomicReference<>();
                boolean[] interrupted = new boolean[1];
                CountDownLatch go = new CountDownLatch(1);
                java.util.concurrent.atomic.AtomicBoolean started = new java.util.concurrent.atomic.AtomicBoolean();
                Thread copier = new Thread(() -> {
                    try {
                        go.await();
                        started.set(true);
                        copy(s, counted);
                    } catch (Throwable e) {
                        failure.set(e);
                    }
                    interrupted[0] = Thread.interrupted();
                }, "probe-copier-" + t);
                copier.start();
                go.countDown();
                // The delay counts from the copy's start, not from the copier's wake-up.
                while (!started.get()) {
                    Thread.onSpinWait();
                }
                long until = System.nanoTime() + delay;
                while (System.nanoTime() < until) {
                    Thread.onSpinWait();
                }
                try {
                    a.close();
                } catch (IllegalStateException e) {
                    messages.merge("close refused: " + e.getMessage(), 1, Integer::sum);
                }
                copier.join(30_000);
                assertThat(copier.isAlive()).isFalse();
                if (a.scope().isAlive()) {
                    a.close();
                }
                if (interrupted[0]) {
                    interruptedAfter++;
                }
                long written = 0;
                while (written < N && backing.get(ValueLayout.JAVA_INT, written * 8) == (int) written + 1) {
                    written++;
                }
                for (long e = written; e < N; e++) {
                    if (backing.get(ValueLayout.JAVA_INT, e * 8) != 0) {
                        wrong.add("trial " + t + ": element " + e + " written after the prefix of " + written);
                        break;
                    }
                }
                Throwable f = failure.get();
                if (f == null) {
                    ok++;
                    if (written != N) {
                        wrong.add("trial " + t + ": completed with " + written + " elements written");
                    }
                } else if (f instanceof IllegalStateException) {
                    stopped++;
                    messages.merge(f.getClass().getSimpleName() + ": " + f.getMessage(), 1, Integer::sum);
                    long missing = written - counted[0];
                    if (missing == 0) {
                        exact++;
                    } else if (missing == 1) {
                        oneShort++;
                    } else {
                        wrong.add("trial " + t + ": " + written + " written, " + counted[0] + " counted");
                    }
                } else {
                    wrong.add("trial " + t + ": " + f);
                }
            }
        }
        List<String> rows = new ArrayList<>();
        rows.add("java\t" + Runtime.version() + "\t" + System.getProperty("java.vendor") + "\t" + System.getProperty("java.vm.name"));
        rows.add("calibration\tone complete copy " + fullCopy + " ns (fastest of the last 100 of 400 warm-up runs);"
                + " closes spread uniformly over 0..1.1 of it, from the copy's start");
        rows.add("trials\t" + TRIALS + "\tcompleted " + ok + "\tstopped by IllegalStateException " + stopped
                + "\tinterrupt status set afterwards " + interruptedAfter);
        rows.add("accounting\tcounted = written " + exact + "\tcounted = written - 1 " + oneShort + "\tother " + wrong.size());
        messages.forEach((m, n) -> rows.add("message\t" + n + "\t" + m));
        TransportFixtures.evidence("n2c-jdk-arena-close-probe.tsv", rows);
        assertThat(wrong).as("the copy stops at an element boundary and writes nothing after the close").isEmpty();
    }

    /** Element e holds e + 1 at byte 8 e (4 bytes of padding after each); {@code counted[0]} follows each step. */
    static void copy(MemorySegment s, long[] counted) {
        for (int e = 0; e < N; e++) {
            s.set(ValueLayout.JAVA_INT, (long) e * 8, e + 1);
            counted[0]++;
        }
    }
}
