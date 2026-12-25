package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.Supplier;

/**
 * One loaded model function with its own inputs and results. Safe to share between threads;
 * used by one owner at a time.
 *
 * <p>Usage: set every input, {@link #submit()}, {@link #await()}, then read outputs. A
 * submitted run must be awaited before the session can close.
 *
 * <p>Ownership: {@link #setInput}, {@link #submit()}, {@link #await}, {@link #output} and
 * {@link #run} each own the session while they execute. A call from another thread meanwhile is
 * refused at once with {@link NpuException.Code#BUSY}; it never waits and never interleaves. So
 * {@link #run} sets its inputs, runs and copies its outputs with no other thread's input or
 * result in between, and {@link #output} returns the shape, type and bytes of one result. A
 * sequence of separate calls (set inputs, submit, await, read outputs) is not one operation: a
 * caller that spreads one across threads, or shares the session while composing one, must
 * serialize the sequence itself or use {@link #run}. {@link #reportJson()}, {@link #isClosed()}
 * and {@link #close()} do not take ownership; {@link #close()} stays non-blocking, and a close
 * between two separate calls of a sequence makes the next call throw
 * {@link NpuException.Code#CLOSED}. Different sessions are independent.
 *
 * <p>Lifetime: every call holds the session open for its duration, so a concurrent
 * {@link #close()} cannot release it underneath the call; that close throws
 * {@link NpuException.Code#BUSY} and leaves the session open and usable. {@link #run} is one
 * call: it holds the session open from its first look at its input map to its last output
 * copy, between its steps as well as within them. A call that starts after a successful close
 * throws {@link NpuException.Code#CLOSED}. An {@link #await()} that is blocked counts as a call
 * in progress.
 *
 * <p>Inputs: an input set with {@link #setInput} stays installed until it is set again or the
 * session closes, so a sequence of separate calls may reuse inputs from an earlier run. {@link #run}
 * never does: it validates a complete request before writing anything and writes every input
 * before it submits (see {@link #run}).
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
    /** The session's single owner (review finding R4); reentrant so that run can own its steps. */
    private final ReentrantLock owner = new ReentrantLock();
    /** True while a run traverses its caller's input map; read and written only by the owner. */
    private boolean readingRequest;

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
        ownedRun("set input " + name, () -> guard.run(session -> {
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
        }));
    }

    /** Starts one run. Every input must be set. */
    public void submit() {
        ownedRun("submit " + signature.name(),
                () -> guard.run(session -> bridge.check(bridge.sessionSubmit(session), "submit " + signature.name())));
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
     * with another thread already waiting or owning the session, {@link NpuException.Code#BUSY}. A
     * wait that times out gives up ownership, so another thread may wait next.
     */
    public boolean await(Duration timeout) {
        long millis = timeout == null ? -1 : Math.max(0, timeout.toMillis());
        return owned("await " + signature.name(), () -> guard.call(session -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment completed = arena.allocate(JAVA_INT);
                bridge.check(bridge.sessionAwait(session, millis, completed), "await " + signature.name());
                return completed.get(JAVA_INT, 0) == 1;
            }
        }));
    }

    /**
     * Copies one output of the last completed run. Its shape, type and bytes come from the same
     * result: no run can complete on this session while the call owns it.
     */
    public Tensor output(String name) {
        Objects.requireNonNull(name, "name");
        return owned("read output " + name, () -> guard.call(session -> {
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
        }));
    }

    /**
     * Runs once with exactly the given inputs and copies every output in signature order. The call
     * owns the session and holds it open from its first look at {@code inputs} to its last output
     * copy: the outputs are those of this call's inputs, and a concurrent {@link #close()} throws
     * {@link NpuException.Code#BUSY} at any point of the run and leaves the session usable.
     *
     * <p>The request: {@code inputs} is read in one traversal into a snapshot, and the call never
     * looks at the map again. The snapshot must name every input of the function exactly once and
     * nothing else, and each tensor must have the declared scalar type, rank and dimensions (a
     * dynamic dimension accepts any positive size) and the byte count they imply. All of it is
     * checked before any input is written. A request that fails a check writes and submits
     * nothing, on a fresh or a reused session alike, and throws:
     * <ul>
     *   <li>{@link NpuException.Code#INVALID_ARGUMENT} for a null name or tensor, a name given
     *       twice, a missing input, or a byte count that does not match the shape;
     *   <li>{@link NpuException.Code#NOT_FOUND} for a name the function has no input for;
     *   <li>{@link NpuException.Code#UNSUPPORTED} for an input whose declared type ABI 2 cannot
     *       transfer;
     *   <li>{@link NpuException.Code#TYPE_MISMATCH} for another scalar type;
     *   <li>{@link NpuException.Code#SHAPE_MISMATCH} for another rank or a dimension that differs
     *       from a static one.
     * </ul>
     *
     * <p>Writes: every input is then written in signature order, and the run is submitted only
     * when all writes succeeded. If the bridge refuses a write (for example an input layout ABI 2
     * cannot fill), the call throws that typed error and submits nothing. Inputs it wrote before
     * the refusal stay installed, but no later {@code run} can consume them, because every run
     * writes all inputs before it submits. A caller that goes on with separate calls after a
     * failed run must set every input again before {@link #submit()}.
     *
     * <p>Caller code: the traversal of {@code inputs} is the only caller code this call executes.
     * A call on this session from that code is refused with {@link NpuException.Code#BUSY},
     * {@link #close()} included, and the run continues unaffected. An exception thrown by the map
     * propagates unchanged, with nothing written.
     */
    public Map<String, Tensor> run(Map<String, Tensor> inputs) {
        Objects.requireNonNull(inputs, "inputs");
        String what = "run " + signature.name();
        // The outer guard call keeps the handle open across the steps; each step's own guard call
        // and ownership are reentrant on this thread.
        return owned(what, () -> guard.call(held -> {
            Map<String, Tensor> request = snapshot(what, inputs);
            validate(what, request);
            for (TensorSpec spec : signature.inputs()) {
                setInput(spec.name(), request.get(spec.name()));
            }
            submit();
            await();
            Map<String, Tensor> outputs = new LinkedHashMap<>();
            for (TensorSpec spec : signature.outputs()) {
                outputs.put(spec.name(), output(spec.name()));
            }
            return outputs;
        }));
    }

    /** One traversal of the caller's map: the only caller code a run executes. */
    private Map<String, Tensor> snapshot(String what, Map<String, Tensor> inputs) {
        Map<String, Tensor> request = new LinkedHashMap<>();
        readingRequest = true;
        try {
            for (Map.Entry<String, Tensor> entry : inputs.entrySet()) {
                String name = entry.getKey();
                Tensor tensor = entry.getValue();
                if (name == null) {
                    throw new NpuException(NpuException.Code.INVALID_ARGUMENT, what + ": an input name is null");
                }
                if (tensor == null) {
                    throw new NpuException(NpuException.Code.INVALID_ARGUMENT, what + ": input " + name + " is null");
                }
                if (request.putIfAbsent(name, tensor) != null) {
                    throw new NpuException(NpuException.Code.INVALID_ARGUMENT, what + ": input " + name + " is given twice");
                }
            }
        } finally {
            readingRequest = false;
        }
        return request;
    }

    /** Checks a whole request against the signature before anything is written. */
    private void validate(String what, Map<String, Tensor> request) {
        Set<String> declared = new LinkedHashSet<>();
        for (TensorSpec spec : signature.inputs()) {
            declared.add(spec.name());
        }
        for (String name : request.keySet()) {
            if (!declared.contains(name)) {
                throw new NpuException(NpuException.Code.NOT_FOUND,
                        what + ": the function has no input " + name + "; its inputs are " + declared);
            }
        }
        List<String> missing = declared.stream().filter(name -> !request.containsKey(name)).toList();
        if (!missing.isEmpty()) {
            throw new NpuException(NpuException.Code.INVALID_ARGUMENT,
                    what + ": inputs not given: " + missing + "; a run sets every input");
        }
        for (TensorSpec spec : signature.inputs()) {
            Tensor tensor = request.get(spec.name());
            String input = what + ": input " + spec.name();
            if (spec.type() == ScalarType.OTHER) {
                throw new NpuException(NpuException.Code.UNSUPPORTED, input + " has a scalar type ABI 2 cannot transfer");
            }
            if (tensor.type() != spec.type()) {
                throw new NpuException(NpuException.Code.TYPE_MISMATCH,
                        input + " expects " + spec.type() + ", got " + tensor.type());
            }
            long[] shape = tensor.shape();
            List<Long> dims = spec.shape();
            if (shape.length != dims.size()) {
                throw new NpuException(NpuException.Code.SHAPE_MISMATCH,
                        input + " expects rank " + dims.size() + ", got " + shape.length);
            }
            long elements = 1;
            for (int d = 0; d < shape.length; d++) {
                long want = dims.get(d);
                if (shape[d] <= 0 || (want >= 0 && shape[d] != want)) {
                    throw new NpuException(NpuException.Code.SHAPE_MISMATCH,
                            input + " expects shape " + dims + ", got " + Arrays.toString(shape));
                }
                elements = multiply(input, elements, shape[d]);
            }
            long bytes = multiply(input, elements, tensor.type().byteSize());
            if (bytes != tensor.byteCount()) {
                throw new NpuException(NpuException.Code.INVALID_ARGUMENT,
                        input + " needs " + bytes + " bytes for shape " + Arrays.toString(shape) + ", got "
                                + tensor.byteCount());
            }
        }
    }

    private static long multiply(String input, long a, long b) {
        try {
            return Math.multiplyExact(a, b);
        } catch (ArithmeticException e) {
            throw new NpuException(NpuException.Code.INVALID_ARGUMENT, input + " has a byte count that overflows", e);
        }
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

    /** Runs body as the session's owner, or refuses at once: CLOSED if closed, BUSY if owned. */
    /**
     * Runs {@code body} as the session's owner: BUSY at once if another thread owns it, CLOSED if
     * it is closed, and BUSY for a call from caller code while this thread's run reads its inputs.
     */
    private <T> T owned(String what, Supplier<T> body) {
        if (!owner.tryLock()) {
            if (guard.isClosed()) {
                throw new NpuException(NpuException.Code.CLOSED, what + ": session " + signature.name() + " is closed");
            }
            throw new NpuException(NpuException.Code.BUSY, what + ": another operation on session " + signature.name()
                    + " is in progress; a session has one owner at a time");
        }
        try {
            if (readingRequest) {
                throw new NpuException(NpuException.Code.BUSY, what + ": called from the input map of a run that owns session "
                        + signature.name());
            }
            return body.get();
        } finally {
            owner.unlock();
        }
    }

    private void ownedRun(String what, Runnable body) {
        owned(what, () -> {
            body.run();
            return null;
        });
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
