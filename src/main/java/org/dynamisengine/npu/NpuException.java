package org.dynamisengine.npu;

/** A failure reported by the native bridge or by this runtime's own state checks. */
public final class NpuException extends RuntimeException {

    private static final long serialVersionUID = 1L;

    /**
     * Failure categories. Native status codes (ABI 2, {@code dynamis_npu.h}) map one to one onto
     * the non-negative codes; negative codes are raised by this runtime before or instead of a
     * native call. The mapping uses only the numeric status: no native message is parsed.
     */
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
        /** The library implements a different ABI or lacks a required feature (negotiated). */
        ABI_MISMATCH(12),
        /** The requested compute policy is one the backend cannot enforce; refused before any load. */
        POLICY_REFUSED(13),
        /** The Java handle was closed. Detected without calling native code. */
        CLOSED(-1),
        /** The native library is missing, or could not be loaded or bound. */
        BRIDGE_UNAVAILABLE(-2),
        /** A native status this runtime does not know. */
        UNKNOWN(-3),
        /** This OS or architecture cannot host the Core AI bridge (not macOS 27 or later on arm64). */
        UNSUPPORTED_PLATFORM(-4),
        /** The library's digest or loaded identity did not match what this runtime expected. */
        LIBRARY_REJECTED(-5);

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
    private final String detail;

    public NpuException(Code code, String message) {
        super(code + ": " + message);
        this.code = code;
        this.detail = message;
    }

    public NpuException(Code code, String message, Throwable cause) {
        super(code + ": " + message, cause);
        this.code = code;
        this.detail = message;
    }

    public Code code() {
        return code;
    }

    /** The message without the code prefix. */
    public String detail() {
        return detail;
    }
}
