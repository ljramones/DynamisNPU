package org.dynamisengine.npu;

/** A failure reported by the native bridge or by this runtime's own state checks. */
public final class NpuException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /** Failure categories. Native status codes map one to one onto the first twelve. */
    public enum Code {
        OK(0),
        INVALID_ARGUMENT(1),
        NOT_FOUND(2),
        UNSUPPORTED(3),
        TYPE_MISMATCH(4),
        SHAPE_MISMATCH(5),
        BUFFER_TOO_SMALL(6),
        BUSY(7),
        STATE(8),
        LOAD_FAILED(9),
        EXECUTION_FAILED(10),
        UNAVAILABLE(11),
        /** The Java handle was closed. Detected without calling native code. */
        CLOSED(-1),
        /** The native library is missing or has an incompatible ABI. */
        BRIDGE_UNAVAILABLE(-2),
        /** A native status this runtime does not know. */
        UNKNOWN(-3);

        private final int status;

        Code(int status) {
            this.status = status;
        }

        /** The native status code, or a negative value for Java-side codes. */
        int status() {
            return status;
        }

        static Code fromStatus(int status) {
            for (Code code : values()) {
                if (code.status == status && status >= 0) {
                    return code;
                }
            }
            return UNKNOWN;
        }
    }

    private final Code code;

    public NpuException(Code code, String message) {
        super(code + ": " + message);
        this.code = code;
    }

    public NpuException(Code code, String message, Throwable cause) {
        super(code + ": " + message, cause);
        this.code = code;
    }

    public Code code() {
        return code;
    }
}
