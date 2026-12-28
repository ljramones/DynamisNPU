package org.dynamisengine.npu;

/**
 * Compute units requested when a model is specialized.
 *
 * <p>A policy is a request. It is not evidence of where work ran: see
 * {@link PlacementRecord}. Of the restrictions, Core AI can enforce only
 * {@link #CPU_ONLY}. A {@code PREFER_*} policy expresses a preference and permits fallback to any
 * available unit. {@link #EXCLUDE_GPU} and {@link #REQUIRE_NEURAL_ENGINE} name restrictions the
 * backend cannot enforce: they are always refused with
 * {@link NpuException.Code#POLICY_REFUSED} before any model is loaded, never weakened to a
 * preference.
 */
public enum ComputePolicy {
    /** Core AI's default: every available compute unit allowed, no preference. */
    DEFAULT(0, "default"),
    /** CPU only. The control arm for placement and agreement checks. */
    CPU_ONLY(1, "cpu-only"),
    PREFER_CPU(2, "prefer-cpu"),
    PREFER_GPU(3, "prefer-gpu"),
    /** A preference only: Core AI may place any operation on any available unit. */
    PREFER_NEURAL_ENGINE(4, "prefer-neural-engine"),
    /** Exclude the GPU. Not enforceable on Core AI while the Neural Engine is allowed: refused. */
    EXCLUDE_GPU(5, "exclude-gpu"),
    /** Run only on the Neural Engine. Not enforceable on Core AI: refused. */
    REQUIRE_NEURAL_ENGINE(6, "require-neural-engine");

    private final int code;
    private final String id;

    ComputePolicy(int code, String id) {
        this.code = code;
        this.id = id;
    }

    int code() {
        return code;
    }

    /**
     * Whether the backend can honour this policy. False only for restrictions it cannot enforce,
     * which {@link NpuRuntime#load} refuses before touching the asset.
     */
    public boolean isEnforceable() {
        return this != EXCLUDE_GPU && this != REQUIRE_NEURAL_ENGINE;
    }

    /** Whether Core AI may use units other than the one requested or preferred. */
    public boolean permitsFallback() {
        return this != CPU_ONLY && isEnforceable();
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
