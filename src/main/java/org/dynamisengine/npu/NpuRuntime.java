package org.dynamisengine.npu;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;

/** Entry point: runtime facts and model loading through the native Core AI bridge. */
public final class NpuRuntime {

    private NpuRuntime() {
    }

    /** Whether the native bridge loaded with a compatible ABI. Never throws. */
    public static boolean isAvailable() {
        return NativeBridge.isAvailable();
    }

    /** The native bridge's ABI version. */
    public static int abiVersion() {
        return NativeBridge.get().abi();
    }

    /** The loaded bridge library's path, for evidence digests. */
    public static Path libraryPath() {
        return NativeBridge.get().libraryPath();
    }

    /**
     * Runtime facts as JSON: OS version, Core AI device architecture name and the
     * available compute unit kinds. Availability is not placement.
     */
    public static String runtimeInfoJson() {
        return NativeBridge.get().runtimeInfo();
    }

    /**
     * Loads and specializes a Core AI {@code .aimodel} asset. Reuses a cached
     * specialization when Core AI has one; {@link NpuModel#placement()} reports which.
     */
    public static NpuModel load(Path asset, ComputePolicy policy) {
        Objects.requireNonNull(asset, "asset");
        Objects.requireNonNull(policy, "policy");
        if (!Files.exists(asset)) {
            throw new NpuException(NpuException.Code.LOAD_FAILED, "no model at " + asset);
        }
        NativeBridge bridge = NativeBridge.get();
        MemorySegment handle;
        try (Arena arena = Arena.ofConfined()) {
            handle = bridge.checkHandle(
                    bridge.modelLoad(arena.allocateFrom(asset.toAbsolutePath().toString()), policy.code()),
                    "load " + asset.getFileName());
        }
        try {
            return new NpuModel(bridge, handle, asset, policy);
        } catch (RuntimeException e) {
            bridge.modelRelease(handle);
            throw e;
        }
    }
}
