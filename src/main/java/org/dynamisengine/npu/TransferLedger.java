package org.dynamisengine.npu;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The Java side's record of tensor movements on one session (N2.4): a snapshot from
 * {@link NpuSession#transferLedger()}. Provider-neutral: it counts what this library's Java code
 * allocated and copied, never what a provider or device did. The bridge's own allocations and copies
 * (staging to its storage and back) are reported by {@link NpuSession#reportJson()}. Movement inside
 * the runtime is not observable and is not counted. Nothing here implies zero-copy, shared storage
 * or a placement.
 *
 * <p>Each entry is cumulative for one declared binding, direction and route since the session
 * opened. A transfer is one call of {@link NpuSession#setInput}, {@link NpuSession#readOutput} or
 * {@link NpuSession#output}, including the calls {@link NpuSession#run} makes. Entries are keyed by
 * the name the caller gave, declared or not. A call refused by the session's state (closed, or owned
 * by another thread) or a run refused by its request checks makes no transfer and adds nothing.
 * <ul>
 *   <li>{@code refused}: transfers that ended before any payload was staged: refused by the Java
 *       checks, or (outputs) by the output's descriptor. Nothing was copied;
 *   <li>{@code attempts}: transfers that allocated their staging buffer;
 *   <li>{@code completed}: attempts whose native call and final Java copy succeeded. An attempt that
 *       did not complete is a failure after staging (a native refusal, a failed copy, a caller arena
 *       closed during the copy);
 *   <li>{@code logicalBytes}: the dense payload of the attempts (element count times width);
 *   <li>{@code accessibleExtentBytes}: the caller-side bytes each attempt could address: a
 *       {@link TensorView}'s extent, or a heap array's length;
 *   <li>{@code stagingBytesAllocated}: the payload staging buffers, one of at least one byte per
 *       attempt, in a confined arena that is closed when the call returns;
 *   <li>{@code temporaryBytesAllocated}: every other byte requested from those confined arenas (the
 *       binding name, the shape and the descriptor out-parameters), refused transfers included,
 *       released when the call returns. Alignment padding inside the arena is not observable;
 *   <li>{@code javaBytesCopied}: bytes copied between Java-managed memory (a {@link Tensor}'s heap
 *       array or a caller {@link TensorView}) and staging;
 *   <li>{@code heapBytesAllocated}: bytes of new heap arrays materialized for results, owned by the
 *       returned {@link Tensor} and released by the garbage collector.
 * </ul>
 */
public record TransferLedger(List<Entry> entries) {

    public enum Direction { INPUT, OUTPUT }

    /** {@code TENSOR}: dense heap {@link Tensor}; {@code VIEW}: strided caller {@link TensorView}. */
    public enum Route { TENSOR, VIEW }

    public record Entry(String binding, Direction direction, Route route, long refused, long attempts, long completed,
                        long logicalBytes, long accessibleExtentBytes, long stagingBytesAllocated,
                        long temporaryBytesAllocated, long javaBytesCopied, long heapBytesAllocated) {
    }

    public TransferLedger {
        entries = List.copyOf(entries);
    }

    /** The entry for one binding, direction and route, or an all-zero entry. */
    public Entry entry(String binding, Direction direction, Route route) {
        for (Entry e : entries) {
            if (e.binding().equals(binding) && e.direction() == direction && e.route() == route) {
                return e;
            }
        }
        return new Entry(binding, direction, route, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }

    /** Mutable, thread-safe accumulator behind a session's ledger. */
    static final class Book {
        private record Key(String binding, Direction direction, Route route) {
        }

        private static final int REFUSED = 0;
        private static final int ATTEMPTS = 1;
        private static final int COMPLETED = 2;
        private static final int LOGICAL = 3;
        private static final int EXTENT = 4;
        private static final int STAGING = 5;
        private static final int TEMPORARY = 6;
        private static final int COPIED = 7;
        private static final int HEAP = 8;

        private final Map<Key, long[]> counts = new LinkedHashMap<>();

        private long[] row(String binding, Direction direction, Route route) {
            return counts.computeIfAbsent(new Key(binding, direction, route), k -> new long[9]);
        }

        synchronized void refused(String binding, Direction direction, Route route) {
            row(binding, direction, route)[REFUSED]++;
        }

        synchronized void staged(String binding, Direction direction, Route route, long logicalBytes, long extentBytes,
                                 long stagingBytes) {
            long[] r = row(binding, direction, route);
            r[ATTEMPTS]++;
            r[LOGICAL] += logicalBytes;
            r[EXTENT] += extentBytes;
            r[STAGING] += stagingBytes;
        }

        synchronized void temporary(String binding, Direction direction, Route route, long bytes) {
            row(binding, direction, route)[TEMPORARY] += bytes;
        }

        synchronized void copied(String binding, Direction direction, Route route, long javaBytes, long heapBytes) {
            long[] r = row(binding, direction, route);
            r[COPIED] += javaBytes;
            r[HEAP] += heapBytes;
        }

        synchronized void completed(String binding, Direction direction, Route route) {
            row(binding, direction, route)[COMPLETED]++;
        }

        synchronized TransferLedger snapshot() {
            List<Entry> out = new ArrayList<>();
            counts.forEach((k, c) -> out.add(new Entry(k.binding(), k.direction(), k.route(), c[REFUSED], c[ATTEMPTS],
                    c[COMPLETED], c[LOGICAL], c[EXTENT], c[STAGING], c[TEMPORARY], c[COPIED], c[HEAP])));
            out.sort(Comparator.comparing(Entry::binding).thenComparing(Entry::direction).thenComparing(Entry::route));
            return new TransferLedger(out);
        }
    }
}
