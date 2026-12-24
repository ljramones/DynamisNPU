package org.dynamisengine.npu;

/** Element types that ABI 1 of the native bridge can describe and transfer. */
public enum ScalarType {
    /** A type the bridge can describe but not transfer. */
    OTHER(0, 0),
    FLOAT32(1, 4),
    FLOAT16(2, 2),
    BFLOAT16(3, 2),
    INT32(4, 4),
    INT64(5, 8),
    INT16(6, 2),
    INT8(7, 1),
    UINT8(8, 1),
    UINT16(9, 2),
    UINT32(10, 4),
    BOOL(11, 1);

    private final int code;
    private final int byteSize;

    ScalarType(int code, int byteSize) {
        this.code = code;
        this.byteSize = byteSize;
    }

    int code() {
        return code;
    }

    /** Bytes per element, or 0 for {@link #OTHER}. */
    public int byteSize() {
        return byteSize;
    }

    static ScalarType fromCode(int code) {
        for (ScalarType type : values()) {
            if (type.code == code) {
                return type;
            }
        }
        return OTHER;
    }
}
