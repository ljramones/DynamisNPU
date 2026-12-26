package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.ADDRESS;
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

/**
 * A specialized Core AI model. Thread-safe. Close it after every session opened from it.
 *
 * <p>Lifetime: every operation holds the model open for its duration (see {@link HandleGuard}).
 * {@link #close()} throws {@link NpuException.Code#BUSY}, leaving the model open, while a
 * session from it is open or another thread is inside a call on it.
 */
public final class NpuModel implements AutoCloseable {

    private final NativeBridge bridge;
    private final HandleGuard guard;
    private final Path asset;
    final String artifactDigest;
    private final ComputePolicy policy;
    final ComputePolicy request;
    final Long preparationNs;
    private final List<String> functionNames;
    private final Map<String, FunctionSignature> signatures;
    private final String reportJson;

    /** Takes ownership of {@code handle}; the caller releases it if this constructor throws. */
    NpuModel(NativeBridge bridge, MemorySegment handle, Path asset, ComputePolicy policy) {
        this(bridge, handle, asset, policy, null);
    }

    NpuModel(NativeBridge bridge, MemorySegment handle, Path asset, ComputePolicy policy, String artifactDigest) {
        this(bridge, handle, asset, policy, artifactDigest, policy, null);
    }

    NpuModel(NativeBridge bridge, MemorySegment handle, Path asset, ComputePolicy policy,
             String artifactDigest, ComputePolicy request, Long begin) {
        this.request = request;
        this.artifactDigest = artifactDigest;
        this.bridge = bridge;
        this.asset = asset;
        this.policy = policy;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment count = arena.allocate(JAVA_INT);
            bridge.check(bridge.modelCountFunctions(handle, count), "dnpu_model_count_functions");
            int n = count.get(JAVA_INT, 0);
            MemorySegment namePointer = arena.allocate(ADDRESS);
            List<String> names = new ArrayList<>(n);
            Map<String, FunctionSignature> described = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                bridge.check(bridge.modelGetFunctionName(handle, i, namePointer), "dnpu_model_get_function_name");
                String name = NativeBridge.readCString(namePointer.get(ADDRESS, 0));
                names.add(name);
                // Names are resolved exactly (BindingNames): two functions with one name would be ambiguous.
                if (described.put(name, describe(handle, name)) != null) {
                    throw new NpuException(NpuException.Code.UNSUPPORTED, "the model declares function " + name + " twice");
                }
            }
            this.functionNames = List.copyOf(names);
            this.signatures = Map.copyOf(described);
        }
        this.reportJson = bridge.modelReport(handle);
        this.guard = new HandleGuard(handle, "model " + asset.getFileName());
        this.preparationNs = begin == null ? null : System.nanoTime() - begin;
        checkAdmission(reportJson);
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
        MemorySegment count = arena.allocate(JAVA_INT);
        bridge.check(bridge.modelCountValues(model, fn, kind, count), "dnpu_model_count_values");
        int n = count.get(JAVA_INT, 0);
        List<TensorSpec> specs = new ArrayList<>(n);
        MemorySegment namePointer = arena.allocate(ADDRESS);
        MemorySegment type = arena.allocate(JAVA_INT);
        MemorySegment rank = arena.allocate(JAVA_INT);
        MemorySegment shape = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
        for (int i = 0; i < n; i++) {
            bridge.check(bridge.modelGetValueName(model, fn, kind, i, namePointer), "dnpu_model_get_value_name");
            MemorySegment name = namePointer.get(ADDRESS, 0);
            String nameText = NativeBridge.readCString(name);
            for (TensorSpec seen : specs) {
                if (seen.name().equals(nameText)) {
                    throw new NpuException(NpuException.Code.UNSUPPORTED, "the function declares value " + nameText
                            + " twice in one direction");
                }
            }
            int status = bridge.modelValueDescriptor(model, fn, kind, name, type, rank, shape, NativeBridge.MAX_RANK);
            if (status == NpuException.Code.UNSUPPORTED.status()) {
                specs.add(new TensorSpec(nameText, ScalarType.OTHER, List.of()));
                continue;
            }
            bridge.check(status, "describe " + nameText);
            int r = rank.get(JAVA_INT, 0);
            if (r < 0 || r > NativeBridge.MAX_RANK) {
                throw new NpuException(NpuException.Code.UNSUPPORTED,
                        nameText + " has rank " + r + "; ABI " + NativeBridge.ABI + " describes at most "
                                + NativeBridge.MAX_RANK);
            }
            List<Long> dims = new ArrayList<>(r);
            for (int d = 0; d < r; d++) {
                dims.add(shape.getAtIndex(JAVA_LONG, d));
            }
            specs.add(new TensorSpec(nameText, ScalarType.fromCode(type.get(JAVA_INT, 0)), dims));
        }
        return specs;
    }

    private void checkAdmission(String report) {
        PlacementRecord facts = PlacementRecord.fromModelReport(report);
        boolean cpu = policy == ComputePolicy.CPU_ONLY;
        if (!policy.isEnforceable() || !policy.id().equals(facts.requestedPolicy())
                || (cpu && (!facts.enforcedRestriction().equals("cpu-only") || facts.fallbackPermitted()
                            || !facts.permittedUnits().equals(List.of("cpu"))))
                || (request != policy && !(cpu && request == ComputePolicy.EXCLUDE_GPU))) {
            throw new NpuException(NpuException.Code.POLICY_REFUSED, "prepared specialization cannot admit this policy");
        }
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

    /**
     * The bridge's specialization report: requested policy, enforced restriction, permitted
     * units, specialization source, and placement fields that stay unknown without evidence.
     */
    public String reportJson() {
        return reportJson;
    }

    /** What is known, and what is not, about where this model's work can run and did run. */
    public PlacementRecord placement() {
        return PlacementRecord.fromModelReport(reportJson);
    }

    /**
     * Opens a session on one function. The model is held open while the session is created, and
     * cannot then be closed until the session is.
     */
    public NpuSession openSession(String function) {
        Objects.requireNonNull(function, "function");
        FunctionSignature signature = signature(function);
        return guard.call(model -> {
            checkAdmission(bridge.modelReport(model));
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ADDRESS);
                bridge.check(bridge.sessionOpen(model, arena.allocateFrom(function), out), "open session " + function);
                MemorySegment session = out.get(ADDRESS, 0);
                try {
                    return new NpuSession(this, signature, session);
                } catch (RuntimeException | Error e) {
                    bridge.sessionRelease(session);
                    throw e;
                }
            }
        });
    }

    public boolean isClosed() {
        return guard.isClosed();
    }

    /**
     * Releases the native model. Idempotent. Throws {@link NpuException.Code#BUSY} and stays
     * open while sessions from it are open or a call on it is in progress.
     */
    @Override
    public void close() {
        guard.close(bridge::modelRelease, bridge, "close model " + asset.getFileName());
    }
}
