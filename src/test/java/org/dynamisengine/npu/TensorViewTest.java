package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import org.junit.jupiter.api.Test;

/**
 * N2.1 and N2.3 at the Java boundary, without the native library: the view's contract (byte strides,
 * extent, alignment, lifetime) and its walker against the independent reference in
 * {@link TransportFixtures}.
 */
class TensorViewTest {

    private static NpuException.Code code(Runnable r) {
        try {
            r.run();
            return NpuException.Code.OK;
        } catch (NpuException e) {
            return e.code();
        }
    }

    @Test
    void rowMajorStridesAreInBytes() {
        assertThat(TensorView.rowMajorByteStrides(ScalarType.FLOAT32, 1, 16, 64)).containsExactly(4096, 256, 4);
        assertThat(TensorView.rowMajorByteStrides(ScalarType.INT32, 1, 16, 1)).containsExactly(64, 4, 4);
        assertThat(TensorView.rowMajorByteStrides(ScalarType.FLOAT16, 2, 3)).containsExactly(6, 2);
        assertThat(TensorView.rowMajorByteStrides(ScalarType.INT64)).isEmpty();
    }

    @Test
    void extentFollowsTheFormulaAndDenseSizeIsIndependent() {
        MemorySegment s = MemorySegment.ofArray(new byte[200]);
        // 16 + 4 + (3-1)*4 + (5-1)*16 = 92
        TensorView v = TensorView.of(s, ScalarType.FLOAT32, new long[] {3, 5}, new long[] {4, 16}, 16);
        assertThat(v.extentBytes()).isEqualTo(92);
        assertThat(v.denseBytes()).isEqualTo(60);
        assertThat(v.elementCount()).isEqualTo(15);
        assertThat(v.isRowMajor()).isFalse();
        assertThat(v.byteOrder()).isEqualTo(ByteOrder.nativeOrder());
        TensorView dense = TensorView.rowMajor(MemorySegment.ofArray(new byte[60]), ScalarType.FLOAT32, 3, 5);
        assertThat(dense.isRowMajor()).isTrue();
        assertThat(dense.extentBytes()).isEqualTo(60);
        TensorView offsetDense = TensorView.of(s, ScalarType.FLOAT32, new long[] {3, 5}, new long[] {20, 4}, 4);
        assertThat(offsetDense.isRowMajor()).as("a dense layout at an offset is not the fast path").isFalse();
        TensorView scalar = TensorView.of(MemorySegment.ofArray(new byte[4]), ScalarType.INT32, new long[0], new long[0], 0);
        assertThat(scalar.extentBytes()).isEqualTo(4);
        assertThat(scalar.elementCount()).isEqualTo(1);
        TensorView empty = TensorView.of(MemorySegment.ofArray(new byte[0]), ScalarType.INT32, new long[] {2, 0},
                new long[] {4, 4}, 0);
        assertThat(empty.extentBytes()).isZero();
        assertThat(empty.denseBytes()).isZero();
    }

    @Test
    void unitDimensionStridesAreIgnored() {
        TensorView v = TensorView.of(MemorySegment.ofArray(new byte[48]), ScalarType.FLOAT32, new long[] {1, 4, 1, 3},
                new long[] {Long.MAX_VALUE - 3, 12, 6, 4}, 0);
        assertThat(v.extentBytes()).isEqualTo(48);
        assertThat(v.isRowMajor()).isTrue();
    }

    @Test
    void theWalkMatchesTheIndependentReference() {
        record L(long[] shape, long[] strides, long offset) {
        }
        List<L> layouts = List.of(new L(new long[] {2, 3, 5}, new long[] {60, 20, 4}, 0),
                new L(new long[] {3, 5}, new long[] {4, 16}, 16),
                new L(new long[] {3, 5}, new long[] {32, 4}, 8),
                new L(new long[] {2, 3, 4}, new long[] {4, 8, 24}, 0),
                new L(new long[] {1, 4, 1, 3}, new long[] {999, 12, 777, 4}, 0),
                new L(new long[] {4}, new long[] {8}, 4),
                new L(new long[] {}, new long[] {}, 8));
        for (L l : layouts) {
            TensorView v = TensorView.of(MemorySegment.ofArray(new byte[256]), ScalarType.FLOAT32, l.shape(), l.strides(),
                    l.offset());
            List<Long> walked = new ArrayList<>();
            v.walk((linear, offset) -> walked.add(offset));
            long[] reference = TransportFixtures.referenceOffsets(l.shape(), l.strides(), l.offset());
            assertThat(walked).as(v.toString()).containsExactly(java.util.Arrays.stream(reference).boxed().toArray(Long[]::new));
        }
    }

    @Test
    void gatherAndScatterMoveExactlyTheElements() {
        long[] shape = {3, 5};
        long[] strides = {4, 16};
        byte[] dense = TransportFixtures.coded(ScalarType.FLOAT32, shape, 0x3E);
        long[] offsets = TransportFixtures.referenceOffsets(shape, strides, 16);
        byte[] storage = TransportFixtures.placed(dense, 4, offsets, 112, (byte) 0x5A);
        TensorView source = TensorView.of(MemorySegment.ofArray(storage.clone()), ScalarType.FLOAT32, shape, strides, 16);
        assertThat(source.toDenseArray()).isEqualTo(dense);

        byte[] target = new byte[112];
        java.util.Arrays.fill(target, (byte) 0x5A);
        TensorView destination = TensorView.of(MemorySegment.ofArray(target), ScalarType.FLOAT32, shape, strides, 16);
        destination.scatterFrom(MemorySegment.ofArray(dense));
        assertThat(target).isEqualTo(storage);
    }

    @Test
    void constructionRefusesMalformedViews() {
        MemorySegment s = MemorySegment.ofArray(new byte[64]);
        assertThat(code(() -> TensorView.of(s, ScalarType.OTHER, new long[] {2}, new long[] {4}, 0)))
                .isEqualTo(NpuException.Code.UNSUPPORTED);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[9], new long[9], 0)))
                .isEqualTo(NpuException.Code.SHAPE_MISMATCH);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3}, new long[] {12}, 0)))
                .isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, -3}, new long[] {12, 4}, 0)))
                .isEqualTo(NpuException.Code.SHAPE_MISMATCH);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3}, new long[] {12, -4}, 0)))
                .isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3}, new long[] {12, 4}, -4)))
                .isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3}, new long[] {12, 4}, 2)))
                .as("misaligned offset").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3}, new long[] {12, 6}, 0)))
                .as("misaligned stride").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {4, 4}, new long[] {16, 4}, 4)))
                .as("extent 68 beyond a 64-byte segment").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {1L << 32, 1L << 32}, new long[] {4, 4}, 0)))
                .as("element count overflow").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {4}, new long[] {Long.MAX_VALUE / 2 - 3}, 0)))
                .as("span overflow").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
    }

    @Test
    void writableNeedsAProofOfNoOverlap() {
        MemorySegment s = MemorySegment.ofArray(new byte[256]);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 2}, new long[] {4, 4}, 0).requireWritable()))
                .as("[2,2]/[1,1] elements").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3, 2}, new long[] {12, 4, 8}, 0)
                .requireWritable())).as("rank-3 collision").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 3}, new long[] {0, 4}, 0).requireWritable()))
                .as("zero stride").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 2}, new long[] {4, 4}, 0).requireReadable()))
                .as("overlap is harmless when only read").isEqualTo(NpuException.Code.OK);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {3, 5}, new long[] {4, 16}, 16)
                .requireWritable())).as("padded transposed control").isEqualTo(NpuException.Code.OK);
        assertThat(code(() -> TensorView.of(s.asReadOnly(), ScalarType.FLOAT32, new long[] {2}, new long[] {4}, 0)
                .requireWritable())).as("read-only memory").isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(() -> TensorView.of(s, ScalarType.FLOAT32, new long[] {2, 0}, new long[] {4, 4}, 0).requireWritable()))
                .as("an empty written view").isEqualTo(NpuException.Code.SHAPE_MISMATCH);
    }

    @Test
    void closedAndForeignThreadMemoryIsRefusedTyped() throws Exception {
        Arena closed = Arena.ofConfined();
        TensorView late = TensorView.rowMajor(closed.allocate(24), ScalarType.FLOAT32, 2, 3);
        closed.close();
        assertThat(code(late::requireReadable)).isEqualTo(NpuException.Code.INVALID_ARGUMENT);
        assertThat(code(late::requireWritable)).isEqualTo(NpuException.Code.INVALID_ARGUMENT);

        try (Arena confined = Arena.ofConfined()) {
            TensorView mine = TensorView.rowMajor(confined.allocate(24), ScalarType.FLOAT32, 2, 3);
            NpuException.Code other = CompletableFuture.supplyAsync(() -> code(mine::requireReadable)).get();
            assertThat(other).isEqualTo(NpuException.Code.INVALID_ARGUMENT);
            assertThat(code(mine::requireReadable)).isEqualTo(NpuException.Code.OK);
        }
    }

    @Test
    void accessorsCopyArrays() {
        TensorView v = TensorView.rowMajor(MemorySegment.ofArray(new byte[24]), ScalarType.FLOAT32, 2, 3);
        v.shape()[0] = 99;
        v.byteStrides()[0] = 99;
        assertThat(v.shape()).containsExactly(2, 3);
        assertThat(v.byteStrides()).containsExactly(12, 4);
        long[] shape = {2, 3};
        TensorView w = TensorView.rowMajor(MemorySegment.ofArray(new byte[24]), ScalarType.FLOAT32, shape);
        shape[0] = 1;
        assertThat(w.shape()).containsExactly(2, 3);
        assertThatThrownBy(() -> TensorView.rowMajor(null, ScalarType.FLOAT32, 1)).isInstanceOf(NullPointerException.class);
        assertThat(ValueLayout.JAVA_FLOAT.order()).isEqualTo(v.byteOrder());
    }
}
