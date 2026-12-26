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
 * declared names exactly. Up to 64 additional keys of at most 128 UTF-16 code units are retained per session. Excess refusals use REFUSAL_OVERFLOW for their route and direction. A call refused by the session's state (closed, or owned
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
 *       array or a caller {@link TensorView}) and staging by copy steps that completed, including
 *       the steps of a copy that then failed (see {@code partialBytesCopied}). For a transfer that
 *       completed this is its dense payload, as before;
 *   <li>{@code heapBytesAllocated}: bytes of new heap arrays materialized for results, owned by the
 *       returned {@link Tensor} and released by the garbage collector;
 *   <li>{@code bridgeBytesCopied}: the dense payload of the bridge's copies that succeeded: for an
 *       input, what {@code dnpu_session_set_input} installed from staging (a committed input); for an
 *       output, what {@code dnpu_session_read_output} copied into staging. A failed Java copy before
 *       an input's native call adds nothing here (the native call is not made); an output copy can
 *       fail after its native read succeeded, so both counts advance for it;
 *   <li>{@code partialBytesCopied}: the part of {@code javaBytesCopied} moved by copies that failed
 *       after they began, that is, a caller arena closed (or otherwise made inaccessible) during the
 *       copy. For an output view these are bytes written to the caller's memory before the failure,
 *       in row-major element order; for an input they were gathered into staging and discarded. The
 *       count is a lower bound: a row-major view is copied in one bulk step, which counts 0 when it
 *       fails, and a strided copy may miss the element whose access the failure interrupted (the
 *       JDK can raise a concurrent close's exception after that element's access);
 *   <li>{@code interruptedCopies}: the copies that failed after they began.
 * </ul>
 * A transfer refused before staging adds only {@code refused} and its temporaries; one that failed
 * after staging adds to {@code attempts} and the byte counts it reached, never to {@code completed}.
 */
public record TransferLedger(List<Entry> entries) {

    /** Aggregate key. The embedded NUL makes this impossible as a declared ABI binding. */
    public static final String REFUSAL_OVERFLOW = "\0overflow";

    public enum Direction { INPUT, OUTPUT }

    /** {@code TENSOR}: dense heap {@link Tensor}; {@code VIEW}: strided caller {@link TensorView}. */
    public enum Route { TENSOR, VIEW }

    public record Entry(String binding, Direction direction, Route route, long refused, long attempts, long completed,
                        long logicalBytes, long accessibleExtentBytes, long stagingBytesAllocated,
                        long temporaryBytesAllocated, long javaBytesCopied, long heapBytesAllocated,
                        long bridgeBytesCopied, long partialBytesCopied, long interruptedCopies) {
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
        return new Entry(binding, direction, route, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }


    /** Totals across every binding, direction and route in this immutable snapshot. */
    public Map<String, Long> totals() {
        Map<String, Long> result = new LinkedHashMap<>();
        result.put("refused", entries.stream().mapToLong(Entry::refused).sum());
        result.put("attempts", entries.stream().mapToLong(Entry::attempts).sum());
        result.put("completed", entries.stream().mapToLong(Entry::completed).sum());
        result.put("logicalBytes", entries.stream().mapToLong(Entry::logicalBytes).sum());
        result.put("accessibleExtentBytes", entries.stream().mapToLong(Entry::accessibleExtentBytes).sum());
        result.put("stagingBytesAllocated", entries.stream().mapToLong(Entry::stagingBytesAllocated).sum());
        result.put("temporaryBytesAllocated", entries.stream().mapToLong(Entry::temporaryBytesAllocated).sum());
        result.put("javaBytesCopied", entries.stream().mapToLong(Entry::javaBytesCopied).sum());
        result.put("heapBytesAllocated", entries.stream().mapToLong(Entry::heapBytesAllocated).sum());
        result.put("bridgeBytesCopied", entries.stream().mapToLong(Entry::bridgeBytesCopied).sum());
        result.put("partialBytesCopied", entries.stream().mapToLong(Entry::partialBytesCopied).sum());
        result.put("interruptedCopies", entries.stream().mapToLong(Entry::interruptedCopies).sum());
        return Map.copyOf(result);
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
        private static final int BRIDGE = 9;
        private static final int PARTIAL = 10;
        private static final int INTERRUPTED = 11;

        private final Map<Key, long[]> counts = new LinkedHashMap<>();

        private final FunctionSignature signature;
        private int retainedUndeclared;

        Book(FunctionSignature signature) {
            this.signature = signature;
        }

        private long[] row(String binding, Direction direction, Route route) {
            return counts.computeIfAbsent(new Key(binding, direction, route), k -> new long[12]);
        }

        synchronized void refused(String binding, Direction direction, Route route) {
            boolean declared = (direction == Direction.INPUT ? signature.inputs() : signature.outputs())
                    .stream().anyMatch(spec -> spec.name().equals(binding));
            String key = binding;
            if (!declared && (binding.length() > 128 || REFUSAL_OVERFLOW.equals(binding))) {
                key = REFUSAL_OVERFLOW;
            } else if (!declared && !counts.containsKey(new Key(binding, direction, route))) {
                if (retainedUndeclared < 64) {
                    retainedUndeclared++;
                } else {
                    key = REFUSAL_OVERFLOW;
                }
            }
            row(key, direction, route)[REFUSED]++;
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

        /** The bridge's native copy of {@code bytes} for this transfer succeeded. */
        synchronized void bridged(String binding, Direction direction, Route route, long bytes) {
            row(binding, direction, route)[BRIDGE] += bytes;
        }

        /** A Java copy failed after it began, having moved {@code bytes} (also booked by {@link #copied}). */
        synchronized void interrupted(String binding, Direction direction, Route route, long bytes) {
            long[] r = row(binding, direction, route);
            r[PARTIAL] += bytes;
            r[INTERRUPTED]++;
        }

        synchronized void completed(String binding, Direction direction, Route route) {
            row(binding, direction, route)[COMPLETED]++;
        }

        synchronized TransferLedger snapshot() {
            List<Entry> out = new ArrayList<>();
            counts.forEach((k, c) -> out.add(new Entry(k.binding(), k.direction(), k.route(), c[REFUSED], c[ATTEMPTS],
                    c[COMPLETED], c[LOGICAL], c[EXTENT], c[STAGING], c[TEMPORARY], c[COPIED], c[HEAP], c[BRIDGE],
                    c[PARTIAL], c[INTERRUPTED])));
            out.sort(Comparator.comparing(Entry::binding).thenComparing(Entry::direction).thenComparing(Entry::route));
            return new TransferLedger(out);
        }
    }
}
