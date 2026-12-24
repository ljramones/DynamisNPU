package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

class TensorTest {

    @Test
    void roundTripsFloatsAndInts() {
        Tensor f = Tensor.ofFloat32(new long[] {2, 2}, new float[] {1f, -2f, 3.5f, 0f});
        assertThat(f.toFloatArray()).containsExactly(1f, -2f, 3.5f, 0f);
        assertThat(f.byteCount()).isEqualTo(16);
        Tensor i = Tensor.ofInt32(new long[] {3}, new int[] {7, -1, 0});
        assertThat(i.toIntArray()).containsExactly(7, -1, 0);
    }

    @Test
    void copiesDefensively() {
        long[] shape = {1, 2};
        byte[] data = new byte[8];
        Tensor t = Tensor.of(ScalarType.FLOAT32, shape, data);
        shape[1] = 99;
        data[0] = 1;
        t.shape()[0] = 42;
        t.bytes()[1] = 1;
        assertThat(t.shape()).containsExactly(1, 2);
        assertThat(t.bytes()).containsOnly((byte) 0);
    }

    @Test
    void rejectsInconsistentShapes() {
        assertThatThrownBy(() -> Tensor.of(ScalarType.FLOAT32, new long[] {2, 2}, new byte[15]))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> Tensor.of(ScalarType.FLOAT32, new long[] {0}, new byte[0]))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> Tensor.of(ScalarType.OTHER, new long[] {1}, new byte[0]))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> Tensor.ofInt32(new long[] {1}, new int[] {1}).toFloatArray())
                .isInstanceOf(IllegalStateException.class);
    }
}
