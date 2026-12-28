package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.ADDRESS;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;

/**
 * Entry point: runtime facts and model loading through the native Core AI bridge.
 *
 * <p>Nothing here needs Apple platform classes: on any other platform every method that needs
 * the bridge throws {@link NpuException.Code#UNSUPPORTED_PLATFORM}, and {@link #isAvailable()}
 * returns false.
 */
public final class NpuRuntime {

    private NpuRuntime() {
    }

    /** Whether the native bridge loaded, verified and negotiated. Never throws. */
    public static boolean isAvailable() {
        return NativeBridge.isAvailable();
    }

    /**
     * Why the bridge is unavailable, typed: {@link NpuException.Code#UNSUPPORTED_PLATFORM},
     * {@link NpuException.Code#BRIDGE_UNAVAILABLE}, {@link NpuException.Code#ABI_MISMATCH} or
     * {@link NpuException.Code#LIBRARY_REJECTED}. Empty when it is available. Never throws.
     */
    public static Optional<NpuException> unavailableReason() {
        return NativeBridge.failure();
    }

    /** The native bridge's ABI version. */
    public static int abiVersion() {
        return NativeBridge.get().abi();
    }

    /** The loaded bridge library's path, for evidence digests. */
    public static Path libraryPath() {
        return NativeBridge.get().libraryPath();
    }

    /** The loaded library: path, digest, whether the digest was pinned, ABI and features. */
    public static BridgeIdentity libraryIdentity() {
        return NativeBridge.get().identity();
    }

    /**
     * Runtime facts as JSON: ABI, features, the bridge's own image path, OS version, Core AI
     * device architecture name, the available compute unit kinds and the policy table.
     * Availability is not placement.
     */
    public static String runtimeInfoJson() {
        return NativeBridge.get().runtimeInfo();
    }

    /**
     * Loads and specializes a Core AI {@code .aimodel} asset. Reuses a cached specialization
     * when Core AI has one; {@link NpuModel#placement()} reports which.
     *
     * <p>A policy the backend cannot enforce ({@link ComputePolicy#isEnforceable()} false) is
     * refused with {@link NpuException.Code#POLICY_REFUSED} before the asset or the bridge is
     * touched. The native bridge refuses it independently.
     */
    public static NpuModel load(Path asset, ComputePolicy policy) {
        return load(asset, policy, null, policy);
    }

    static NpuModel load(Path asset, ComputePolicy policy, String artifactDigest, ComputePolicy request) {
        long begin = System.nanoTime();
        Objects.requireNonNull(asset, "asset");
        Objects.requireNonNull(policy, "policy");
        if (!policy.isEnforceable()) {
            throw new NpuException(NpuException.Code.POLICY_REFUSED, "policy " + policy.id()
                    + " refused before specialization: Core AI can enforce only cpu-only; it cannot exclude the GPU "
                    + "while the Neural Engine is allowed, nor require the Neural Engine");
        }
        if (!Files.exists(asset)) {
            throw new NpuException(NpuException.Code.LOAD_FAILED, "no model at " + asset);
        }
        NativeBridge bridge = NativeBridge.get();
        MemorySegment handle;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ADDRESS);
            bridge.check(bridge.modelOpen(arena.allocateFrom(asset.toAbsolutePath().toString()), policy.code(), out),
                    "load " + asset.getFileName());
            handle = out.get(ADDRESS, 0);
        }
        try {
            return new NpuModel(bridge, handle, asset, policy, artifactDigest, request, begin);
        } catch (RuntimeException | Error e) {
            bridge.modelRelease(handle);
            throw e;
        }
    }
}
