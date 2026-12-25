package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * One loaded model function with its own inputs and results. Thread-safe.
 *
 * <p>Usage: set every input, {@link #submit()}, {@link #await()}, then read outputs. A
 * submitted run must be awaited before the session can close.
 *
 * <p>Lifetime: every call holds the session open for its duration, so a concurrent
 * {@link #close()} cannot release it underneath the call; that close throws
 * {@link NpuException.Code#BUSY} and leaves the session open. A call that starts after a
 * successful close throws {@link NpuException.Code#CLOSED}. An {@link #await()} that is
 * blocked counts as a call in progress.
 *
 * <p>Copies (explicit copy path): each input is copied Java heap to a confined native arena,
 * then by the bridge into a Core AI NDArray it owns. Each output is copied by the bridge from
 * the Core AI NDArray into a confined native arena, then to the Java heap. No native memory
 * outlives the call that allocated it.
 */
public final class NpuSession implements AutoCloseable {

    private final NpuModel model;
    private final NativeBridge bridge;
    private final FunctionSignature signature;
    private final HandleGuard guard;

    NpuSession(NpuModel model, FunctionSignature signature, MemorySegment handle) {
        this.model = model;
        this.bridge = model.bridge();
        this.signature = signature;
        this.guard = new HandleGuard(handle, "session " + signature.name());
    }

    public FunctionSignature signature() {
        return signature;
    }

    /** Copies {@code tensor} into the named input. Type, shape and size must match exactly. */
    public void setInput(String name, Tensor tensor) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(tensor, "tensor");
        guard.run(session -> {
            try (Arena arena = Arena.ofConfined()) {
                long[] shape = tensor.shape();
                if (shape.length > NativeBridge.MAX_RANK) {
                    throw new NpuException(NpuException.Code.SHAPE_MISMATCH,
                            "input " + name + " has rank " + shape.length + "; at most " + NativeBridge.MAX_RANK);
                }
                MemorySegment dims = arena.allocate(JAVA_LONG, Math.max(1, shape.length));
                for (int d = 0; d < shape.length; d++) {
                    dims.setAtIndex(JAVA_LONG, d, shape[d]);
                }
                byte[] bytes = tensor.bytesUnsafe();
                MemorySegment data = arena.allocate(Math.max(1, bytes.length), 16);
                MemorySegment.copy(bytes, 0, data, JAVA_BYTE, 0, bytes.length);
                bridge.check(bridge.sessionSetInput(session, arena.allocateFrom(name), tensor.type().code(),
                        shape.length, dims, data, bytes.length), "set input " + name);
            }
        });
    }

    /** Starts one run. Every input must be set. */
    public void submit() {
        guard.run(session -> bridge.check(bridge.sessionSubmit(session), "submit " + signature.name()));
    }

    /** Waits for the submitted run. Throws {@link NpuException.Code#EXECUTION_FAILED} if it failed. */
    public void await() {
        if (!await(null)) {
            throw new NpuException(NpuException.Code.STATE, "unbounded wait returned before completion");
        }
    }

    /**
     * Waits up to {@code timeout} (null waits indefinitely). Returns true when the run completed,
     * false when it is still pending. A failed run throws
     * {@link NpuException.Code#EXECUTION_FAILED}; with nothing pending, {@link NpuException.Code#STATE};
     * with another thread already waiting, {@link NpuException.Code#BUSY}.
     */
    public boolean await(Duration timeout) {
        long millis = timeout == null ? -1 : Math.max(0, timeout.toMillis());
        return guard.call(session -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment completed = arena.allocate(JAVA_INT);
                bridge.check(bridge.sessionAwait(session, millis, completed), "await " + signature.name());
                return completed.get(JAVA_INT, 0) == 1;
            }
        });
    }

    /** Copies one output of the last completed run. */
    public Tensor output(String name) {
        Objects.requireNonNull(name, "name");
        return guard.call(session -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cName = arena.allocateFrom(name);
                MemorySegment type = arena.allocate(JAVA_INT);
                MemorySegment rank = arena.allocate(JAVA_INT);
                MemorySegment dims = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
                MemorySegment byteCount = arena.allocate(JAVA_LONG);
                bridge.check(bridge.sessionOutputDescriptor(session, cName, type, rank, dims, NativeBridge.MAX_RANK,
                        byteCount), "describe output " + name);
                int r = rank.get(JAVA_INT, 0);
                if (r < 0 || r > NativeBridge.MAX_RANK) {
                    throw new NpuException(NpuException.Code.UNSUPPORTED, name + " has rank " + r);
                }
                long[] shape = new long[r];
                for (int d = 0; d < r; d++) {
                    shape[d] = dims.getAtIndex(JAVA_LONG, d);
                }
                long size = byteCount.get(JAVA_LONG, 0);
                if (size < 0 || size > Integer.MAX_VALUE - 8) {
                    throw new NpuException(NpuException.Code.UNSUPPORTED,
                            name + " has " + size + " bytes; the heap copy path is limited to 2 GiB");
                }
                MemorySegment scratch = arena.allocate(Math.max(1, size), 16);
                bridge.check(bridge.sessionReadOutput(session, cName, scratch, size), "read output " + name);
                byte[] bytes = scratch.asSlice(0, size).toArray(JAVA_BYTE);
                return Tensor.adopt(ScalarType.fromCode(type.get(JAVA_INT, 0)), shape, bytes);
            }
        });
    }

    /** Sets every input, runs once, waits, and copies every output in signature order. */
    public Map<String, Tensor> run(Map<String, Tensor> inputs) {
        inputs.forEach(this::setInput);
        submit();
        await();
        Map<String, Tensor> outputs = new LinkedHashMap<>();
        for (TensorSpec spec : signature.outputs()) {
            outputs.put(spec.name(), output(spec.name()));
        }
        return outputs;
    }

    /** The bridge's per-value layout and copy record for the last completed run. */
    public String reportJson() {
        return guard.call(bridge::sessionReport);
    }

    public NpuModel model() {
        return model;
    }

    public boolean isClosed() {
        return guard.isClosed();
    }

    /**
     * Releases the session. Idempotent. Throws {@link NpuException.Code#BUSY}, staying open, while
     * a run is unobserved or another call on the session is in progress.
     */
    @Override
    public void close() {
        guard.close(bridge::sessionRelease, bridge, "close session " + signature.name());
    }
}
