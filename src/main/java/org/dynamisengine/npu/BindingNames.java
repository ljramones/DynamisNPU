package org.dynamisengine.npu;

/**
 * Exact identity of function and binding names (N2 corrections, finding A).
 *
 * <p>A name is compared with the declared names as an exact Java string: case-sensitive, with nothing
 * trimmed, normalized, replaced or truncated. The C ABI carries a name as NUL-terminated UTF-8, so
 * a name that cannot make that trip unchanged is malformed and refused with
 * {@link NpuException.Code#INVALID_ARGUMENT} before any staging or native call:
 * <ul>
 *   <li>a name containing U+0000, which the C string would end at (so "x\0suffix" would reach x);
 *   <li>a name containing an unpaired surrogate, which UTF-8 cannot encode and which FFM's string
 *       conversion would replace.
 * </ul>
 * Every other name is well formed, including any valid Unicode. A well-formed name that is not
 * declared for the requested direction is {@link NpuException.Code#NOT_FOUND}.
 */
final class BindingNames {

    private BindingNames() {
    }

    /** Throws {@link NpuException.Code#INVALID_ARGUMENT} unless {@code name} survives the C ABI unchanged. */
    static void requireWellFormed(String what, String kind, String name) {
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            if (c == 0) {
                throw new NpuException(NpuException.Code.INVALID_ARGUMENT, what + ": the " + kind
                        + " name contains U+0000 at index " + i + "; a name ends at U+0000 in the C ABI, so it is refused");
            }
            if (Character.isHighSurrogate(c) && i + 1 < name.length() && Character.isLowSurrogate(name.charAt(i + 1))) {
                i++;
            } else if (Character.isSurrogate(c)) {
                throw new NpuException(NpuException.Code.INVALID_ARGUMENT, what + ": the " + kind
                        + " name has an unpaired surrogate U+" + String.format("%04X", (int) c) + " at index " + i
                        + "; it cannot be encoded as UTF-8, so it is refused");
            }
        }
    }
}
