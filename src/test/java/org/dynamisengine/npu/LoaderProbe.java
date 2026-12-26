package org.dynamisengine.npu;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Child-process probe for {@link LoaderIsolationTest}: tries to load the bridge as configured
 * by system properties, prints one {@code RESULT} line, then shows the JVM is still usable
 * after a failed load (threads run, a second attempt fails the same typed way, nothing
 * crashes). Loads no model.
 */
public final class LoaderProbe {

    private LoaderProbe() {
    }

    public static void main(String[] args) throws Exception {
        boolean available = NpuRuntime.isAvailable();
        String code = NpuRuntime.unavailableReason().map(e -> e.code().name()).orElse("OK");
        String detail = NpuRuntime.unavailableReason().map(NpuException::detail).orElse("");
        StringBuilder line = new StringBuilder("RESULT available=").append(available).append(" code=").append(code);
        if (available) {
            BridgeIdentity id = NpuRuntime.libraryIdentity();
            line.append(" abi=").append(id.abi()).append(" source=").append(id.source())
                    .append(" pinned=").append(id.digestPinned()).append(" sha256=").append(id.sha256())
                    .append(" features=0x").append(Long.toHexString(id.features()))
                    .append(" path=").append(id.path());
        }
        System.out.println(line);
        System.out.println("DETAIL " + detail.replace('\n', ' '));

        // A failed load leaves the JVM usable, and every later use of the bridge fails with the
        // same code. (Runtime facts are a non-inference entry point.)
        String second;
        try {
            NpuRuntime.runtimeInfoJson();
            second = "OK";
        } catch (NpuException e) {
            second = e.code().name();
        }
        System.out.println("SECOND " + second);
        if (available) {
            // A missing asset is refused in Java before the bridge is called.
            try {
                NpuRuntime.load(Path.of("/nonexistent/probe.aimodel"), ComputePolicy.CPU_ONLY);
                System.out.println("MISSING NO-EXCEPTION");
            } catch (NpuException e) {
                System.out.println("MISSING " + e.code().name());
            }
        }
        try (var pool = Executors.newFixedThreadPool(4)) {
            List<Future<Long>> sums = new ArrayList<>();
            for (int t = 0; t < 4; t++) {
                final int base = t;
                sums.add(pool.submit(() -> {
                    long s = 0;
                    for (int i = 0; i < 1_000_000; i++) {
                        s += (i ^ base) & 7;
                    }
                    return s;
                }));
            }
            long total = 0;
            for (Future<Long> f : sums) {
                total += f.get();
            }
            System.out.println("USABLE " + (total > 0));
        }
    }
}
