package org.dynamisengine.npu;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.List;

/**
 * N2.2 test support, independent of the production layout walkers ({@link TensorView#walk} and
 * Layout.swift): coordinate-coded fixtures, reference element offsets computed from coordinates by
 * division, and a byte detector that reports digests and the first mismatching coordinates.
 */
final class TransportFixtures {

    static final ByteOrder ORDER = ByteOrder.nativeOrder();

    private TransportFixtures() {
    }

    /** Row-major coordinates of a linear index. */
    static long[] coordinates(long[] shape, long linear) {
        long[] index = new long[shape.length];
        long rest = linear;
        for (int d = shape.length - 1; d >= 0; d--) {
            index[d] = rest % shape[d];
            rest /= shape[d];
        }
        return index;
    }

    static long count(long[] shape) {
        long n = 1;
        for (long d : shape) {
            n *= d;
        }
        return n;
    }

    /**
     * Reference byte offsets of every logical element, in row-major order, from coordinates:
     * {@code offset + sum(index[d] * byteStrides[d])}, ignoring extent-1 dimensions.
     */
    static long[] referenceOffsets(long[] shape, long[] byteStrides, long byteOffset) {
        long n = count(shape);
        long[] out = new long[(int) n];
        for (long linear = 0; linear < n; linear++) {
            long[] index = coordinates(shape, linear);
            long offset = byteOffset;
            for (int d = 0; d < shape.length; d++) {
                if (shape[d] > 1) {
                    offset += index[d] * byteStrides[d];
                }
            }
            out[(int) linear] = offset;
        }
        return out;
    }

    /**
     * Reference extent of a non-empty view: one past the last byte any element touches, found by
     * enumerating every element's reference offset rather than from the extent formula.
     */
    static long referenceExtent(long[] shape, long[] byteStrides, long byteOffset, int width) {
        long end = 0;
        for (long offset : referenceOffsets(shape, byteStrides, byteOffset)) {
            end = Math.max(end, offset + width);
        }
        return end;
    }

    static long[] times(long[] elementStrides, int width) {
        return Arrays.stream(elementStrides).map(s -> s * width).toArray();
    }

    /**
     * Coordinate-coded dense row-major bytes: element {@code linear} of binding {@code tag} has a value
     * that encodes both, so a misplaced element or a value from another binding is visible. 4-byte:
     * {@code tag << 24 | linear}; 2-byte: {@code tag << 12 | linear}; 1-byte: {@code tag ^ linear};
     * 8-byte: {@code tag << 56 | linear}. Bits only: no value is interpreted.
     */
    static byte[] coded(ScalarType type, long[] shape, int tag) {
        int width = type.byteSize();
        int n = (int) count(shape);
        MemorySegment out = MemorySegment.ofArray(new byte[n * width]);
        for (int i = 0; i < n; i++) {
            switch (width) {
                case 4 -> out.set(ValueLayout.JAVA_INT_UNALIGNED, (long) i * 4, (tag << 24) | (i & 0xFFFFFF));
                case 2 -> out.set(ValueLayout.JAVA_SHORT_UNALIGNED, (long) i * 2, (short) ((tag << 12) | (i & 0xFFF)));
                case 1 -> out.set(ValueLayout.JAVA_BYTE, i, (byte) (tag ^ i));
                case 8 -> out.set(ValueLayout.JAVA_LONG_UNALIGNED, (long) i * 8, ((long) tag << 56) | i);
                default -> throw new IllegalArgumentException("width " + width);
            }
        }
        return out.toArray(ValueLayout.JAVA_BYTE);
    }

    /** Native-order bytes of int values. */
    static byte[] ints(int... values) {
        MemorySegment out = MemorySegment.ofArray(new byte[values.length * 4]);
        for (int i = 0; i < values.length; i++) {
            out.set(ValueLayout.JAVA_INT_UNALIGNED, i * 4L, values[i]);
        }
        return out.toArray(ValueLayout.JAVA_BYTE);
    }

    /** Native-order bytes of float bit patterns (raw: NaN payloads preserved). */
    static byte[] floatBits(int... bits) {
        return ints(bits);
    }

    /** Places dense elements at reference offsets in a canary-filled array of {@code storageBytes}. */
    static byte[] placed(byte[] dense, int width, long[] offsets, long storageBytes, byte canary) {
        byte[] out = new byte[(int) storageBytes];
        Arrays.fill(out, canary);
        for (int e = 0; e < offsets.length; e++) {
            System.arraycopy(dense, e * width, out, (int) offsets[e], width);
        }
        return out;
    }

    /** Gathers elements at reference offsets into dense row-major bytes. */
    static byte[] gathered(byte[] storage, int width, long[] offsets) {
        byte[] out = new byte[offsets.length * width];
        for (int e = 0; e < offsets.length; e++) {
            System.arraycopy(storage, (int) offsets[e], out, e * width, width);
        }
        return out;
    }

    /** Bytes of {@code storage} not covered by any element (padding, prefix, tail). */
    static boolean[] covered(long storageBytes, int width, long[] offsets) {
        boolean[] c = new boolean[(int) storageBytes];
        for (long o : offsets) {
            for (int k = 0; k < width; k++) {
                c[(int) o + k] = true;
            }
        }
        return c;
    }

    /** True when every byte not covered by an element still holds {@code canary}. */
    static boolean canariesIntact(byte[] storage, boolean[] covered, byte canary) {
        for (int i = 0; i < storage.length; i++) {
            if (!covered[i] && storage[i] != canary) {
                return false;
            }
        }
        return true;
    }

    /** A detector verdict: equality, digests and the first mismatching element. */
    record Verdict(String what, boolean equal, String expectedSha256, String actualSha256, long firstMismatch,
                   long[] firstMismatchCoordinates, String expectedElement, String actualElement) {

        String line() {
            return what + "\t" + (equal ? "EQUAL" : "MISMATCH") + "\texpected=" + expectedSha256 + "\tactual="
                    + actualSha256 + (equal ? "" : "\tfirst=" + firstMismatch + " at " + Arrays.toString(firstMismatchCoordinates)
                    + " expected " + expectedElement + " actual " + actualElement);
        }
    }

    /** Compares dense row-major bytes element by element; no tolerance. */
    static Verdict detect(String what, byte[] expected, byte[] actual, long[] shape, int width) {
        long first = -1;
        int n = Math.max(expected.length, actual.length) / width;
        for (int e = 0; e < n && first < 0; e++) {
            for (int k = 0; k < width; k++) {
                int i = e * width + k;
                if (i >= expected.length || i >= actual.length || expected[i] != actual[i]) {
                    first = e;
                    break;
                }
            }
        }
        if (first < 0 && expected.length != actual.length) {
            first = Math.min(expected.length, actual.length) / width;
        }
        boolean equal = first < 0;
        long[] coords = equal ? new long[0] : coordinates(shape, Math.min(first, Math.max(0, count(shape) - 1)));
        return new Verdict(what, equal, sha256(expected), sha256(actual), first, coords,
                equal ? "" : element(expected, first, width), equal ? "" : element(actual, first, width));
    }

    private static String element(byte[] bytes, long e, int width) {
        int from = (int) (e * width);
        if (from + width > bytes.length) {
            return "(absent)";
        }
        return HexFormat.of().formatHex(bytes, from, from + width);
    }

    static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    /** A view over a fresh segment of {@code segmentBytes} filled with {@code canary}. */
    static MemorySegment canarySegment(Arena arena, long segmentBytes, byte canary) {
        MemorySegment s = arena.allocate(Math.max(1, segmentBytes), 16);
        s.fill(canary);
        return s.asSlice(0, segmentBytes);
    }

    /** Appends evidence lines under target/n2-evidence (the delivery collects them). */
    static void evidence(String file, List<String> lines) {
        try {
            Path dir = Path.of(System.getProperty("dynamisnpu.n2.evidence", "target/n2-evidence"));
            Files.createDirectories(dir);
            Files.write(dir.resolve(file), lines, java.nio.file.StandardOpenOption.CREATE,
                    java.nio.file.StandardOpenOption.APPEND);
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }
}
