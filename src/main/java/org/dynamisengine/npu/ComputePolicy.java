package org.dynamisengine.npu;

/**
 * Compute units requested when a model is specialized.
 *
 * <p>A policy is a request. It is not evidence of where work ran: see
 * {@link PlacementRecord}.
 */
public enum ComputePolicy {
    /** Core AI's default: every available compute unit allowed, no preference. */
    DEFAULT(0, "default"),
    /** CPU only. The control arm for placement and agreement checks. */
    CPU_ONLY(1, "cpu-only"),
    PREFER_CPU(2, "prefer-cpu"),
    PREFER_GPU(3, "prefer-gpu"),
    PREFER_NEURAL_ENGINE(4, "prefer-neural-engine");

    private final int code;
    private final String id;

    ComputePolicy(int code, String id) {
        this.code = code;
        this.id = id;
    }

    int code() {
        return code;
    }

    /** The policy name used by the native comparator and in evidence records. */
    public String id() {
        return id;
    }

    /** Parses an {@link #id()}. */
    public static ComputePolicy fromId(String id) {
        for (ComputePolicy policy : values()) {
            if (policy.id.equals(id)) {
                return policy;
            }
        }
        throw new IllegalArgumentException("unknown compute policy: " + id);
    }
}
