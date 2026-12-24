package org.dynamisengine.npu;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * A dense tensor held on the Java heap: contiguous, row-major, native byte order.
 *
 * <p>This is the explicit copy path of N0. Every transfer to or from the bridge
 * copies these bytes; the bridge never retains Java memory.
 */
public final class Tensor {

    private final ScalarType type;
    private final long[] shape;
    private final byte[] data;

    private Tensor(ScalarType type, long[] shape, byte[] data) {
        this.type = type;
        this.shape = shape;
        this.data = data;
    }

    /** Copies {@code data}. Its length must equal the element count times the element size. */
    public static Tensor of(ScalarType type, long[] shape, byte[] data) {
        Objects.requireNonNull(type, "type");
        if (type == ScalarType.OTHER) {
            throw new IllegalArgumentException("cannot build a tensor of type OTHER");
        }
        long[] dims = shape.clone();
        long elements = 1;
        for (long d : dims) {
            if (d <= 0) {
                throw new IllegalArgumentException("dimensions must be positive: " + Arrays.toString(dims));
            }
            elements = Math.multiplyExact(elements, d);
        }
        long bytes = Math.multiplyExact(elements, type.byteSize());
        if (bytes != data.length) {
            throw new IllegalArgumentException(
                    "shape " + Arrays.toString(dims) + " of " + type + " needs " + bytes + " bytes, got " + data.length);
        }
        return new Tensor(type, dims, data.clone());
    }

    public static Tensor ofFloat32(long[] shape, float[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        buffer.asFloatBuffer().put(values);
        return of(ScalarType.FLOAT32, shape, buffer.array());
    }

    public static Tensor ofInt32(long[] shape, int[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        buffer.asIntBuffer().put(values);
        return of(ScalarType.INT32, shape, buffer.array());
    }

    /** Wraps bytes the caller has handed over. Package-private: used for bridge results. */
    static Tensor adopt(ScalarType type, long[] shape, byte[] data) {
        return new Tensor(type, shape.clone(), data);
    }

    public ScalarType type() {
        return type;
    }

    public long[] shape() {
        return shape.clone();
    }

    public List<Long> shapeList() {
        return Arrays.stream(shape).boxed().toList();
    }

    public int rank() {
        return shape.length;
    }

    public long elementCount() {
        return Arrays.stream(shape).reduce(1L, Math::multiplyExact);
    }

    public int byteCount() {
        return data.length;
    }

    /** A copy of the raw bytes. */
    public byte[] bytes() {
        return data.clone();
    }

    byte[] bytesUnsafe() {
        return data;
    }

    public float[] toFloatArray() {
        requireType(ScalarType.FLOAT32);
        float[] values = new float[data.length / Float.BYTES];
        ByteBuffer.wrap(data).order(ByteOrder.nativeOrder()).asFloatBuffer().get(values);
        return values;
    }

    public int[] toIntArray() {
        requireType(ScalarType.INT32);
        int[] values = new int[data.length / Integer.BYTES];
        ByteBuffer.wrap(data).order(ByteOrder.nativeOrder()).asIntBuffer().get(values);
        return values;
    }

    private void requireType(ScalarType expected) {
        if (type != expected) {
            throw new IllegalStateException("tensor is " + type + ", not " + expected);
        }
    }

    @Override
    public boolean equals(Object other) {
        return other instanceof Tensor t
                && type == t.type
                && Arrays.equals(shape, t.shape)
                && Arrays.equals(data, t.data);
    }

    @Override
    public int hashCode() {
        return 31 * (31 * type.hashCode() + Arrays.hashCode(shape)) + Arrays.hashCode(data);
    }

    @Override
    public String toString() {
        return "Tensor[" + type + " " + Arrays.toString(shape) + ", " + data.length + " bytes]";
    }
}
