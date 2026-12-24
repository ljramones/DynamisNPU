package org.dynamisengine.npu;

import java.util.List;
import java.util.Objects;

/**
 * A named, typed value in a function signature.
 *
 * @param name  the value's name in the model
 * @param type  its element type
 * @param shape its dimensions; {@code -1} marks a dynamic dimension
 */
public record TensorSpec(String name, ScalarType type, List<Long> shape) {

    public TensorSpec {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(type, "type");
        shape = List.copyOf(shape);
    }

    /** Whether every dimension is known. */
    public boolean isStatic() {
        return shape.stream().allMatch(d -> d >= 0);
    }

    /** Element count for a static shape. */
    public long elementCount() {
        if (!isStatic()) {
            throw new IllegalStateException(name + " has a dynamic shape " + shape);
        }
        return shape.stream().mapToLong(Long::longValue).reduce(1L, Math::multiplyExact);
    }
}
