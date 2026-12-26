package org.dynamisengine.npu;

import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Objects;

/**
 * A strided view of caller-owned memory for the explicit-copy transfer path (N2).
 *
 * <p>A view names a {@link MemorySegment}, a {@link ScalarType}, a shape, one stride per dimension
 * in <em>bytes</em> and a byte offset of element (0, ..., 0) from the segment's start. Element
 * {@code (i0, ..., iN)} occupies {@code type.byteSize()} bytes at
 * {@code byteOffset + i0 * byteStrides[0] + ... + iN * byteStrides[N]}. A dimension of extent 1
 * never moves the offset, so its stride is ignored. Values are in the platform's native byte order
 * ({@link #byteOrder()}); nothing is converted.
 *
 * <p>This is a provider-neutral, common-contract type: it describes caller memory only and says
 * nothing about how or where a provider stores tensors.
 *
 * <p>Construction checks everything that does not depend on use and throws {@link NpuException}:
 * <ul>
 *   <li>{@link NpuException.Code#UNSUPPORTED} for {@link ScalarType#OTHER}, which has no width;
 *   <li>{@link NpuException.Code#SHAPE_MISMATCH} for a rank above 8 or a negative dimension;
 *   <li>{@link NpuException.Code#INVALID_ARGUMENT} for a stride count that differs from the rank,
 *       a negative stride or offset, an offset or moving stride that is not a multiple of the
 *       element width (element alignment relative to the segment), arithmetic that overflows a
 *       {@code long}, or an extent beyond the segment.
 * </ul>
 * The extent, the exclusive end of the addressed bytes, is
 * {@code byteOffset + width + sum((shape[d] - 1) * byteStrides[d])} over dimensions of extent above 1,
 * or 0 for a view with no elements. The dense size, {@code elementCount * width}, is computed
 * independently.
 *
 * <p>Use adds direction-specific checks, made by {@link NpuSession} before any native call: a view
 * that is read (an input source) may repeat elements (zero or overlapping strides read an element
 * twice, harmlessly); a view that is written (an output destination) must be writable and provably
 * free of overlap, with positive dimensions (see {@link #requireWritable()}). Both need the segment
 * alive and accessible from the calling thread.
 *
 * <p>Lifetime: a view does not own its memory. It is valid while its segment's scope is alive. A
 * transfer reads or writes it only during the call; afterwards the caller may change or close it.
 */
public final class TensorView {

    private final MemorySegment segment;
    private final ScalarType type;
    private final long[] shape;
    private final long[] byteStrides;
    private final long byteOffset;
    private final long elementCount;
    private final long denseBytes;
    private final long extentBytes;
    private final boolean rowMajor;

    private TensorView(MemorySegment segment, ScalarType type, long[] shape, long[] byteStrides, long byteOffset,
                       long elementCount, long denseBytes, long extentBytes, boolean rowMajor) {
        this.segment = segment;
        this.type = type;
        this.shape = shape;
        this.byteStrides = byteStrides;
        this.byteOffset = byteOffset;
        this.elementCount = elementCount;
        this.denseBytes = denseBytes;
        this.extentBytes = extentBytes;
        this.rowMajor = rowMajor;
    }

    /** A view with explicit byte strides and byte offset. */
    public static TensorView of(MemorySegment segment, ScalarType type, long[] shape, long[] byteStrides,
                                long byteOffset) {
        Objects.requireNonNull(segment, "segment");
        Objects.requireNonNull(type, "type");
        long[] dims = Objects.requireNonNull(shape, "shape").clone();
        long[] strides = Objects.requireNonNull(byteStrides, "byteStrides").clone();
        int width = type.byteSize();
        if (width == 0) {
            throw new NpuException(NpuException.Code.UNSUPPORTED, "scalar type OTHER has no element width");
        }
        if (dims.length > NativeBridge.MAX_RANK) {
            throw new NpuException(NpuException.Code.SHAPE_MISMATCH,
                    "rank " + dims.length + "; at most " + NativeBridge.MAX_RANK);
        }
        if (strides.length != dims.length) {
            throw invalid(strides.length + " byte strides for rank " + dims.length);
        }
        for (int d = 0; d < dims.length; d++) {
            if (dims[d] < 0) {
                throw new NpuException(NpuException.Code.SHAPE_MISMATCH, "dimension " + d + " is " + dims[d]);
            }
        }
        if (byteOffset < 0) {
            throw invalid("negative byte offset " + byteOffset);
        }
        if (byteOffset % width != 0) {
            throw invalid("byte offset " + byteOffset + " is not a multiple of the " + width + "-byte element width");
        }
        long count = elementCount(dims);
        long dense = multiply(count, width, "dense byte count");
        for (int d = 0; d < dims.length; d++) {
            if (strides[d] < 0) {
                throw invalid("negative byte stride " + strides[d] + " in dimension " + d);
            }
            if (dims[d] > 1 && strides[d] % width != 0) {
                throw invalid("byte stride " + strides[d] + " in dimension " + d + " is not a multiple of the "
                        + width + "-byte element width");
            }
        }
        long extent = 0;
        if (count > 0) {
            extent = add(byteOffset, width, "extent");
            for (int d = 0; d < dims.length; d++) {
                if (dims[d] > 1) {
                    extent = add(extent, multiply(dims[d] - 1, strides[d], "span of dimension " + d), "extent");
                }
            }
        }
        if (extent > segment.byteSize()) {
            throw invalid("view addresses " + extent + " bytes; its segment holds " + segment.byteSize());
        }
        return new TensorView(segment, type, dims, strides, byteOffset, count, dense, extent,
                isRowMajor(dims, strides, width, byteOffset));
    }

    /** A dense row-major view at offset 0. */
    public static TensorView rowMajor(MemorySegment segment, ScalarType type, long... shape) {
        return of(segment, type, shape, rowMajorByteStrides(type, shape), 0);
    }

    /** Row-major byte strides for {@code shape}: the last dimension moves by the element width. */
    public static long[] rowMajorByteStrides(ScalarType type, long... shape) {
        Objects.requireNonNull(type, "type");
        long[] strides = new long[shape.length];
        long step = type.byteSize();
        for (int d = shape.length - 1; d >= 0; d--) {
            strides[d] = step;
            step = multiply(step, Math.max(shape[d], 1), "row-major stride");
        }
        return strides;
    }

    public MemorySegment segment() {
        return segment;
    }

    public ScalarType type() {
        return type;
    }

    public long[] shape() {
        return shape.clone();
    }

    /** Strides in bytes, one per dimension. */
    public long[] byteStrides() {
        return byteStrides.clone();
    }

    public long byteOffset() {
        return byteOffset;
    }

    public int rank() {
        return shape.length;
    }

    public long elementCount() {
        return elementCount;
    }

    /** Bytes of the dense row-major form: {@code elementCount() * type().byteSize()}. */
    public long denseBytes() {
        return denseBytes;
    }

    /** Exclusive end of the addressed bytes in the segment (0 when the view has no elements). */
    public long extentBytes() {
        return extentBytes;
    }

    /** True when the view is the dense row-major form at offset 0. */
    public boolean isRowMajor() {
        return rowMajor;
    }

    /** Always the platform's native order: views transfer bytes unconverted. */
    public ByteOrder byteOrder() {
        return ByteOrder.nativeOrder();
    }

    /**
     * Checks that the view can be read now: its segment is alive and accessible from this thread.
     * Throws {@link NpuException.Code#INVALID_ARGUMENT} otherwise.
     */
    public void requireReadable() {
        if (!segment.scope().isAlive()) {
            throw invalid("the view's memory has been released (its arena is closed)");
        }
        if (!segment.isAccessibleBy(Thread.currentThread())) {
            throw invalid("the view's memory is confined to another thread");
        }
    }

    /**
     * Checks that the view can be written now: readable, not read-only, every dimension positive,
     * and distinct elements provably at distinct bytes. The proof is conservative: taking the
     * dimensions of extent above 1 in increasing stride order, each stride must reach past the last
     * byte the smaller strides can address ({@code stride >= reach + width}); a zero stride on such a
     * dimension fails it. Throws {@link NpuException.Code#INVALID_ARGUMENT} (a malformed
     * destination) or {@link NpuException.Code#SHAPE_MISMATCH} (an empty dimension).
     */
    public void requireWritable() {
        requireReadable();
        if (segment.isReadOnly()) {
            throw invalid("the view's memory is read-only");
        }
        for (int d = 0; d < shape.length; d++) {
            if (shape[d] == 0) {
                throw new NpuException(NpuException.Code.SHAPE_MISMATCH,
                        "a written view needs positive dimensions; dimension " + d + " is 0");
            }
        }
        requireNonOverlapping(shape, byteStrides, type.byteSize());
    }

    /** The conservative injectivity proof shared, as a rule, with the bridge's native layout check. */
    static void requireNonOverlapping(long[] shape, long[] byteStrides, int width) {
        Integer[] moving = new Integer[shape.length];
        int n = 0;
        for (int d = 0; d < shape.length; d++) {
            if (shape[d] > 1) {
                moving[n++] = d;
            }
        }
        Integer[] order = Arrays.copyOf(moving, n);
        Arrays.sort(order, (a, b) -> byteStrides[a] != byteStrides[b]
                ? Long.compare(byteStrides[a], byteStrides[b]) : Integer.compare(a, b));
        long reach = 0;
        for (int d : order) {
            long needed = add(reach, width, "reachable byte offset");
            if (byteStrides[d] < needed) {
                throw invalid("written view shape " + Arrays.toString(shape) + " byte strides "
                        + Arrays.toString(byteStrides) + ": distinct elements could share storage (dimension " + d
                        + " stride " + byteStrides[d] + " bytes does not reach past byte " + reach + ")");
            }
            reach = add(reach, multiply(shape[d] - 1, byteStrides[d], "span of dimension " + d), "reachable byte offset");
        }
    }

    /**
     * Bytes a copy between a view and dense staging has moved in steps that completed (N2
     * corrections, finding B). After a failed copy it holds the progress made before the failure:
     * <ul>
     *   <li>a row-major view is copied in one bulk step, so its progress is all or nothing as far as
     *       this count can tell: a failed bulk step counts 0 bytes, whatever the JDK moved inside it;
     *   <li>any other view is copied one element per step, in row-major element order, so the count is
     *       exact for elements whose step returned. When the caller's arena is closed concurrently, the
     *       JDK can stop the copy with an exception raised after an element's access but before its step
     *       returns; that element is not counted, so the count may be one element short.
     * </ul>
     * Not shared between threads: each copy has its own.
     */
    static final class Moved {
        long bytes;
    }

    /** Copies the view's elements, in row-major order, densely into {@code dense} from offset 0. */
    void gatherTo(MemorySegment dense) {
        gatherTo(dense, new Moved());
    }

    /** As {@link #gatherTo(MemorySegment)}, recording progress in {@code moved} as each step completes. */
    void gatherTo(MemorySegment dense, Moved moved) {
        if (rowMajor) {
            MemorySegment.copy(segment, byteOffset, dense, 0, denseBytes);
            moved.bytes = denseBytes;
            return;
        }
        int width = type.byteSize();
        walk((linear, offset) -> {
            MemorySegment.copy(segment, offset, dense, linear * width, width);
            moved.bytes += width;
            CopySeam.afterElement(false, linear + 1);
        });
    }

    /** Copies dense row-major bytes from {@code dense} into the view's elements. */
    void scatterFrom(MemorySegment dense) {
        scatterFrom(dense, new Moved());
    }

    /**
     * As {@link #scatterFrom(MemorySegment)}, recording progress in {@code moved} as each step
     * completes. Elements are written in row-major element order, so a copy that fails part-way has
     * written exactly the elements before the failing one (see {@link Moved} for what the count sees).
     */
    void scatterFrom(MemorySegment dense, Moved moved) {
        if (rowMajor) {
            MemorySegment.copy(dense, 0, segment, byteOffset, denseBytes);
            moved.bytes = denseBytes;
            return;
        }
        int width = type.byteSize();
        walk((linear, offset) -> {
            MemorySegment.copy(dense, linear * width, segment, offset, width);
            moved.bytes += width;
            CopySeam.afterElement(true, linear + 1);
        });
    }

    @FunctionalInterface
    interface ElementVisitor {
        void visit(long linear, long byteOffset);
    }

    /** Visits every element in row-major order with its byte offset in the segment. */
    void walk(ElementVisitor visitor) {
        if (elementCount == 0) {
            return;
        }
        int rank = shape.length;
        long[] index = new long[rank];
        long offset = byteOffset;
        for (long linear = 0; linear < elementCount; linear++) {
            visitor.visit(linear, offset);
            for (int d = rank - 1; d >= 0; d--) {
                index[d]++;
                long step = shape[d] > 1 ? byteStrides[d] : 0;
                offset += step;
                if (index[d] < shape[d]) {
                    break;
                }
                offset -= step * shape[d];
                index[d] = 0;
            }
        }
    }

    /** The view's elements as a dense row-major byte array (a copy). */
    byte[] toDenseArray() {
        if (denseBytes > Integer.MAX_VALUE - 8) {
            throw new NpuException(NpuException.Code.UNSUPPORTED, denseBytes + " bytes exceed a Java array");
        }
        byte[] out = new byte[(int) denseBytes];
        gatherTo(MemorySegment.ofArray(out));
        return out;
    }

    static long elementCount(long[] shape) {
        long count = 1;
        for (int d = 0; d < shape.length; d++) {
            count = multiply(count, shape[d], "element count");
        }
        return count;
    }

    private static boolean isRowMajor(long[] shape, long[] strides, int width, long offset) {
        if (offset != 0) {
            return false;
        }
        long expected = width;
        for (int d = shape.length - 1; d >= 0; d--) {
            if (shape[d] > 1 && strides[d] != expected) {
                return false;
            }
            try {
                expected = Math.multiplyExact(expected, Math.max(shape[d], 1));
            } catch (ArithmeticException e) {
                return false;
            }
        }
        return true;
    }

    static long multiply(long a, long b, String what) {
        try {
            return Math.multiplyExact(a, b);
        } catch (ArithmeticException e) {
            throw invalid(what + " overflows: " + a + " * " + b);
        }
    }

    static long add(long a, long b, String what) {
        try {
            return Math.addExact(a, b);
        } catch (ArithmeticException e) {
            throw invalid(what + " overflows: " + a + " + " + b);
        }
    }

    private static NpuException invalid(String message) {
        return new NpuException(NpuException.Code.INVALID_ARGUMENT, message);
    }

    @Override
    public String toString() {
        return "TensorView[" + type + " " + Arrays.toString(shape) + " byteStrides " + Arrays.toString(byteStrides)
                + " offset " + byteOffset + " extent " + extentBytes + " of " + segment.byteSize() + "]";
    }
}
