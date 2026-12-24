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
import java.util.concurrent.atomic.AtomicReference;

/**
 * One loaded model function with its own inputs and results.
 *
 * <p>Usage: set every input, {@link #submit()}, {@link #await()}, then read outputs. A
 * submitted run must be awaited before the session can close; closing earlier throws
 * {@link NpuException.Code#BUSY} and leaves the session open.
 *
 * <p>Copies (N0 explicit copy path): each input is copied Java heap to native scratch, then
 * by the bridge into a Core AI NDArray. Each output is copied by the bridge from the Core AI
 * NDArray into native scratch, then to the Java heap.
 */
public final class NpuSession implements AutoCloseable {

    private final NpuModel model;
    private final NativeBridge bridge;
    private final FunctionSignature signature;
    private final AtomicReference<MemorySegment> handle;

    NpuSession(NpuModel model, FunctionSignature signature, MemorySegment handle) {
        this.model = model;
        this.bridge = model.bridge();
        this.signature = signature;
        this.handle = new AtomicReference<>(handle);
    }

    public FunctionSignature signature() {
        return signature;
    }

    private MemorySegment handle() {
        MemorySegment current = handle.get();
        if (current == null) {
            throw new NpuException(NpuException.Code.CLOSED, "session " + signature.name() + " is closed");
        }
        return current;
    }

    /** Copies {@code tensor} into the named input. Type, shape and size must match exactly. */
    public void setInput(String name, Tensor tensor) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(tensor, "tensor");
        MemorySegment session = handle();
        try (Arena arena = Arena.ofConfined()) {
            long[] shape = tensor.shape();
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
    }

    /** Starts one run. Every input must be set. */
    public void submit() {
        bridge.check(bridge.sessionSubmit(handle()), "submit " + signature.name());
    }

    /** Waits for the submitted run. Throws {@link NpuException.Code#EXECUTION_FAILED} if it failed. */
    public void await() {
        if (!await(null)) {
            throw new NpuException(NpuException.Code.STATE, "unbounded wait returned before completion");
        }
    }

    /**
     * Waits up to {@code timeout} (null waits indefinitely). Returns true when the run completed,
     * false when it is still pending.
     */
    public boolean await(Duration timeout) {
        long millis = timeout == null ? -1 : Math.max(0, timeout.toMillis());
        int outcome = bridge.sessionWait(handle(), millis);
        if (outcome == 1) {
            return true;
        }
        if (outcome == 0) {
            return false;
        }
        String message = bridge.lastError();
        NpuException.Code code = message.startsWith("no run is pending") ? NpuException.Code.STATE
                : message.startsWith("another thread") ? NpuException.Code.BUSY
                : message.startsWith("unknown or released") ? NpuException.Code.STATE
                : NpuException.Code.EXECUTION_FAILED;
        throw new NpuException(code, "await " + signature.name() + ": " + message);
    }

    /** Copies one output of the last completed run. */
    public Tensor output(String name) {
        Objects.requireNonNull(name, "name");
        MemorySegment session = handle();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cName = arena.allocateFrom(name);
            MemorySegment type = arena.allocate(JAVA_INT);
            MemorySegment rank = arena.allocate(JAVA_INT);
            MemorySegment dims = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
            MemorySegment byteCount = arena.allocate(JAVA_LONG);
            bridge.check(bridge.sessionOutputDescriptor(session, cName, type, rank, dims, NativeBridge.MAX_RANK,
                    byteCount), "describe output " + name);
            int r = rank.get(JAVA_INT, 0);
            if (r > NativeBridge.MAX_RANK) {
                throw new NpuException(NpuException.Code.UNSUPPORTED, name + " has rank " + r);
            }
            long[] shape = new long[r];
            for (int d = 0; d < r; d++) {
                shape[d] = dims.getAtIndex(JAVA_LONG, d);
            }
            long size = byteCount.get(JAVA_LONG, 0);
            if (size > Integer.MAX_VALUE - 8) {
                throw new NpuException(NpuException.Code.UNSUPPORTED,
                        name + " has " + size + " bytes; the heap copy path is limited to 2 GiB");
            }
            MemorySegment scratch = arena.allocate(Math.max(1, size), 16);
            bridge.check(bridge.sessionReadOutput(session, cName, scratch, size), "read output " + name);
            byte[] bytes = scratch.asSlice(0, size).toArray(JAVA_BYTE);
            return Tensor.adopt(ScalarType.fromCode(type.get(JAVA_INT, 0)), shape, bytes);
        }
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
        return bridge.sessionReport(handle());
    }

    public NpuModel model() {
        return model;
    }

    public boolean isClosed() {
        return handle.get() == null;
    }

    /** Releases the session. Idempotent. Throws BUSY, staying open, while a run is unobserved. */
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
            bridge.check(bridge.sessionRelease(current), "close session " + signature.name());
            handle.set(null);
        }
    }
}
