package org.dynamisengine.npu;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Private N1 race check for the session corrections (not part of the candidate). Runs on the class
 * path of a build's classes and test classes, against its test-hook library.
 *
 * <pre>RunCloseRace iterations seed flags</pre>
 *
 * Each iteration opens a synthetic session (flags 0: input x; flags 8: inputs x and w), starts two
 * runner threads that call run with their own inputs until the session is closed, and one closer
 * that waits a seeded random number of spins and then calls close until it succeeds. Verdicts come
 * from invariants, never from timing: with the native counters of input writes and backend runs,
 * every write and every backend run must belong to a run that returned its own result
 * (writes == inputs x successful runs, runs == successful runs), every run must return its own
 * input, and every failure must be BUSY or CLOSED. Exit 0 when all hold, 1 otherwise.
 */
public final class RunCloseRace {

    private RunCloseRace() {
    }

    public static void main(String[] args) throws Exception {
        int iterations = Integer.parseInt(args[0]);
        long seed = Long.parseLong(args[1]);
        int flags = Integer.parseInt(args[2]);
        int inputs = (flags & TestHooks.FLAG_TWO_INPUTS) != 0 ? 2 : 1;
        Random random = new Random(seed);
        AtomicLong ok = new AtomicLong();
        AtomicLong busy = new AtomicLong();
        AtomicLong closed = new AtomicLong();
        AtomicLong other = new AtomicLong();
        AtomicLong mixed = new AtomicLong();
        long lostWrites = 0;
        long lostRuns = 0;
        long closeBusy = 0;
        long iterationsWithLoss = 0;
        List<String> otherSamples = new ArrayList<>();
        try (ExecutorService pool = Executors.newFixedThreadPool(3)) {
            for (int i = 0; i < iterations; i++) {
                int spins = random.nextInt(40_000);
                long okBefore = ok.get();
                try (NpuModel model = TestHooks.model(flags, 2, 4)) {
                    NpuSession session = model.openSession("main");
                    CyclicBarrier start = new CyclicBarrier(3);
                    List<Future<?>> runners = new ArrayList<>();
                    for (int r = 0; r < 2; r++) {
                        float base = 1000f * (r + 1) + i;
                        runners.add(pool.submit(() -> {
                            Tensor x = coded(base);
                            Tensor w = coded(base * 3);
                            Map<String, Tensor> request = inputs == 2 ? Map.of("x", x, "w", w) : Map.of("x", x);
                            Tensor expected = inputs == 2 ? sum(x, w) : x;
                            start.await(10, TimeUnit.SECONDS);
                            for (int n = 0; n < 400 && !session.isClosed(); n++) {
                                try {
                                    Tensor y = session.run(request).get("y");
                                    (y.equals(expected) ? ok : mixed).incrementAndGet();
                                } catch (NpuException e) {
                                    switch (e.code()) {
                                        case BUSY -> busy.incrementAndGet();
                                        case CLOSED -> closed.incrementAndGet();
                                        default -> {
                                            other.incrementAndGet();
                                            synchronized (otherSamples) {
                                                if (otherSamples.size() < 10) {
                                                    otherSamples.add(e.code() + ": " + e.getMessage());
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            return null;
                        }));
                    }
                    Future<Long> closer = pool.submit(() -> {
                        start.await(10, TimeUnit.SECONDS);
                        long sink = 0;
                        for (int s = 0; s < spins; s++) {
                            sink += s ^ (sink >>> 3);
                            Thread.onSpinWait();
                        }
                        long refused = 0;
                        for (long attempt = 0; attempt < 50_000_000L; attempt++) {
                            try {
                                session.close();
                                return refused + (sink == 42 ? 0 : 0);
                            } catch (NpuException e) {
                                if (e.code() != NpuException.Code.BUSY) {
                                    throw e;
                                }
                                refused++;
                                Thread.onSpinWait();
                            }
                        }
                        throw new IllegalStateException("close never succeeded");
                    });
                    closeBusy += closer.get(60, TimeUnit.SECONDS);
                    for (Future<?> f : runners) {
                        f.get(60, TimeUnit.SECONDS);
                    }
                    long[] counters = TestHooks.counters(model);
                    long okHere = ok.get() - okBefore;
                    long lw = counters[0] - inputs * okHere;
                    long lr = counters[1] - okHere;
                    lostWrites += lw;
                    lostRuns += lr;
                    if (lw != 0 || lr != 0) {
                        iterationsWithLoss++;
                    }
                }
            }
        }
        long[] census = TestHooks.census();
        boolean pass = lostWrites == 0 && lostRuns == 0 && mixed.get() == 0 && other.get() == 0 && census[0] == 0
                && census[1] == 0;
        System.out.printf("{\"iterations\":%d,\"seed\":%d,\"flags\":%d,\"ok\":%d,\"busy\":%d,\"closed\":%d,\"mixed\":%d,"
                        + "\"other\":%d,\"lost_writes\":%d,\"lost_runs\":%d,\"iterations_with_loss\":%d,"
                        + "\"close_busy\":%d,\"census\":[%d,%d],\"other_samples\":%s,\"pass\":%b}%n",
                iterations, seed, flags, ok.get(), busy.get(), closed.get(), mixed.get(), other.get(), lostWrites, lostRuns,
                iterationsWithLoss, closeBusy, census[0], census[1], quote(otherSamples), pass);
        System.exit(pass ? 0 : 1);
    }

    private static Tensor coded(float base) {
        float[] values = new float[8];
        for (int i = 0; i < values.length; i++) {
            values[i] = base + i;
        }
        return Tensor.ofFloat32(new long[] {2, 4}, values);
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

    private static String quote(List<String> items) {
        StringBuilder b = new StringBuilder("[");
        for (int i = 0; i < items.size(); i++) {
            b.append(i == 0 ? "" : ",").append('"').append(items.get(i).replace("\\", "\\\\").replace("\"", "'")).append('"');
        }
        return b.append(']').toString();
    }
}
