package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * A specialized Core AI model. Thread-safe. Close it after every session opened from it.
 */
public final class NpuModel implements AutoCloseable {

    private final NativeBridge bridge;
    private final AtomicReference<MemorySegment> handle;
    private final Path asset;
    private final ComputePolicy policy;
    private final List<String> functionNames;
    private final Map<String, FunctionSignature> signatures;
    private final String reportJson;

    NpuModel(NativeBridge bridge, MemorySegment handle, Path asset, ComputePolicy policy) {
        this.bridge = bridge;
        this.handle = new AtomicReference<>(handle);
        this.asset = asset;
        this.policy = policy;
        int count = bridge.modelFunctionCount(handle);
        if (count < 0) {
            throw new NpuException(NpuException.Code.STATE, "dnpu_model_function_count: " + bridge.lastError());
        }
        List<String> names = new ArrayList<>(count);
        Map<String, FunctionSignature> described = new LinkedHashMap<>();
        for (int i = 0; i < count; i++) {
            String name = NativeBridge.readCString(
                    bridge.checkHandle(bridge.modelFunctionName(handle, i), "dnpu_model_function_name"));
            names.add(name);
            described.put(name, describe(handle, name));
        }
        this.functionNames = List.copyOf(names);
        this.signatures = Map.copyOf(described);
        this.reportJson = bridge.modelReport(handle);
    }

    private FunctionSignature describe(MemorySegment model, String function) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment fn = arena.allocateFrom(function);
            return new FunctionSignature(function,
                    values(arena, model, fn, NativeBridge.VALUE_INPUT),
                    values(arena, model, fn, NativeBridge.VALUE_OUTPUT),
                    values(arena, model, fn, NativeBridge.VALUE_STATE));
        }
    }

    private List<TensorSpec> values(Arena arena, MemorySegment model, MemorySegment fn, int kind) {
        int count = bridge.modelValueCount(model, fn, kind);
        if (count < 0) {
            throw new NpuException(NpuException.Code.NOT_FOUND, "dnpu_model_value_count: " + bridge.lastError());
        }
        List<TensorSpec> specs = new ArrayList<>(count);
        MemorySegment type = arena.allocate(JAVA_INT);
        MemorySegment rank = arena.allocate(JAVA_INT);
        MemorySegment shape = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
        for (int i = 0; i < count; i++) {
            MemorySegment namePointer = bridge.checkHandle(bridge.modelValueName(model, fn, kind, i),
                    "dnpu_model_value_name");
            String name = NativeBridge.readCString(namePointer);
            int status = bridge.modelValueDescriptor(model, fn, kind, namePointer, type, rank, shape,
                    NativeBridge.MAX_RANK);
            if (status == NpuException.Code.UNSUPPORTED.status()) {
                specs.add(new TensorSpec(name, ScalarType.OTHER, List.of()));
                continue;
            }
            bridge.check(status, "describe " + name);
            int r = rank.get(JAVA_INT, 0);
            if (r > NativeBridge.MAX_RANK) {
                throw new NpuException(NpuException.Code.UNSUPPORTED,
                        name + " has rank " + r + "; ABI 1 describes at most " + NativeBridge.MAX_RANK);
            }
            List<Long> dims = new ArrayList<>(r);
            for (int d = 0; d < r; d++) {
                dims.add(shape.getAtIndex(JAVA_LONG, d));
            }
            specs.add(new TensorSpec(name, ScalarType.fromCode(type.get(JAVA_INT, 0)), dims));
        }
        return specs;
    }

    MemorySegment handle() {
        MemorySegment current = handle.get();
        if (current == null) {
            throw new NpuException(NpuException.Code.CLOSED, "model " + asset.getFileName() + " is closed");
        }
        return current;
    }

    NativeBridge bridge() {
        return bridge;
    }

    public Path asset() {
        return asset;
    }

    public ComputePolicy policy() {
        return policy;
    }

    public List<String> functionNames() {
        return functionNames;
    }

    public FunctionSignature signature(String function) {
        FunctionSignature signature = signatures.get(function);
        if (signature == null) {
            throw new NpuException(NpuException.Code.NOT_FOUND,
                    "function '" + function + "' not found; have " + functionNames);
        }
        return signature;
    }

    /** The bridge's specialization report: requested policy, allowed units, cache source. */
    public String reportJson() {
        return reportJson;
    }

    /** What is known, and what is not, about where this model's work can run and did run. */
    public PlacementRecord placement() {
        return PlacementRecord.fromModelReport(reportJson);
    }

    /** Opens a session on one function. Close sessions before the model. */
    public NpuSession openSession(String function) {
        Objects.requireNonNull(function, "function");
        FunctionSignature signature = signature(function);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment session = bridge.checkHandle(
                    bridge.sessionCreate(handle(), arena.allocateFrom(function)), "open session " + function);
            return new NpuSession(this, signature, session);
        }
    }

    public boolean isClosed() {
        return handle.get() == null;
    }

    /**
     * Releases the native model. Idempotent. Throws {@link NpuException.Code#BUSY} and stays
     * open while sessions from it are open.
     */
    @Override
    public void close() {
        MemorySegment current = handle.get();
        if (current == null) {
            return;
        }
        synchronized (this) {
            if (handle.get() == null) {
                return;
            }
            bridge.check(bridge.modelRelease(current), "close model " + asset.getFileName());
            handle.set(null);
        }
    }
}
