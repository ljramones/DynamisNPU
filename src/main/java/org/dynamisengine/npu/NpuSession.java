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
 * <p>Binding names: every method that takes a binding name resolves it against the function's
 * declared inputs or outputs, for its direction, before it stages anything or makes any native
 * call. A name matches only a declared name equal to it as a Java string: case-sensitive, and never
 * trimmed, normalized, replaced or truncated. A name the C ABI could not carry unchanged is
 * {@link NpuException.Code#INVALID_ARGUMENT}: one that contains U+0000 (a C string would end there,
 * so x followed by U+0000 and a suffix would otherwise reach x), or an unpaired surrogate (UTF-8
 * cannot encode it).
 * Any other name that is not declared for the direction, including a name of the other direction,
 * is {@link NpuException.Code#NOT_FOUND}. A refusal is recorded in the {@link TransferLedger} under
 * the bounded refusal-name rules documented there.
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
 *
 * <p>Strided caller memory (N2): {@link #setInput(String, TensorView)} gathers a view's elements
 * from caller memory into the confined arena (one copy), and the bridge copies them into its
 * NDArray (a second copy). {@link #readOutput(String, TensorView)} has the bridge copy the output
 * into the arena and then scatters it into the caller's view. Every movement the Java side makes is
 * counted in {@link #transferLedger()}; the bridge's own copies are in {@link #reportJson()}.
 * Nothing is shared with the runtime: every transfer is a copy, and no zero-copy path exists.
 */
public final class NpuSession implements AutoCloseable {

    final String sessionId = java.util.UUID.randomUUID().toString();
    private final NpuModel model;
    private final NativeBridge bridge;
    private final FunctionSignature signature;
    private final HandleGuard guard;
    /** The session's single owner (review finding R4); reentrant so that run can own its steps. */
    private final ReentrantLock owner = new ReentrantLock();
    /** True while a run traverses its caller's input map; read and written only by the owner. */
    private boolean readingRequest;
    /** Java-side movements, by binding, direction and route (N2.4). */
    private final TransferLedger.Book ledger;

    NpuSession(NpuModel model, FunctionSignature signature, MemorySegment handle) {
        this.model = model;
        this.bridge = model.bridge();
        this.signature = signature;
        this.ledger = new TransferLedger.Book(signature);
        this.guard = new HandleGuard(handle, "session " + signature.name());
    }

    public FunctionSignature signature() {
        return signature;
    }

    /**
     * Copies {@code tensor} into the named input. Type, shape and size must match exactly. Checked
     * before anything is staged or any native call, in this order: the rank is at most 8
     * ({@link NpuException.Code#SHAPE_MISMATCH}), the payload is within the per-transfer limit
     * ({@link NpuException.Code#UNSUPPORTED}), and the name is well formed
     * ({@link NpuException.Code#INVALID_ARGUMENT}, see "Binding names" above) and exactly a declared input
     * ({@link NpuException.Code#NOT_FOUND}). The bridge then checks the type, shape and byte count.
     */
    public void setInput(String name, Tensor tensor) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(tensor, "tensor");
        String what = "set input " + name;
        TransferLedger.Direction in = TransferLedger.Direction.INPUT;
        TransferLedger.Route route = TransferLedger.Route.TENSOR;
        ownedRun(what, () -> guard.run(session -> {
            long[] shape = tensor.shape();
            byte[] bytes = tensor.bytesUnsafe();
            try {
                if (shape.length > NativeBridge.MAX_RANK) {
                    throw new NpuException(NpuException.Code.SHAPE_MISMATCH,
                            "input " + name + " has rank " + shape.length + "; at most " + NativeBridge.MAX_RANK);
                }
                requireWithinBound(what, bytes.length);
                inputSpec(what, name);
            } catch (RuntimeException e) {
                ledger.refused(name, in, route);
                throw e;
            }
            long staging = 0;
            CountingArena arena = new CountingArena();
            try (arena) {
                MemorySegment dims = arena.allocate(JAVA_LONG, Math.max(1, shape.length));
                for (int d = 0; d < shape.length; d++) {
                    dims.setAtIndex(JAVA_LONG, d, shape[d]);
                }
                MemorySegment data = arena.allocate(Math.max(1, bytes.length), 16);
                staging = data.byteSize();
                ledger.staged(name, in, route, bytes.length, bytes.length, staging);
                MemorySegment.copy(bytes, 0, data, JAVA_BYTE, 0, bytes.length);
                ledger.copied(name, in, route, bytes.length, 0);
                bridge.check(bridge.sessionSetInput(session, arena.allocateFrom(name), tensor.type().code(),
                        shape.length, dims, data, bytes.length), what);
                ledger.bridged(name, in, route, bytes.length);
                ledger.completed(name, in, route);
            } finally {
                ledger.temporary(name, in, route, arena.requested() - staging);
            }
        }));
    }

    /**
     * Copies the elements of a strided caller view into the named input (N2). Checked before any
     * native call, in this order: the name is well formed ({@link NpuException.Code#INVALID_ARGUMENT}, see
     * "Binding names" above) and is exactly a declared input ({@link NpuException.Code#NOT_FOUND}), its declared
     * type can be transferred ({@link NpuException.Code#UNSUPPORTED}) and equals the view's
     * ({@link NpuException.Code#TYPE_MISMATCH}), the rank and every dimension match, dimensions are
     * positive and a dynamic dimension accepts any positive size ({@link NpuException.Code#SHAPE_MISMATCH}),
     * and the view's memory is alive and accessible from this thread
     * ({@link NpuException.Code#INVALID_ARGUMENT}). A dense payload of more than 2,147,483,639 bytes,
     * the N2 per-transfer limit (a policy applied to the dense payload, not to the view's
     * extent), is {@link NpuException.Code#UNSUPPORTED}. The view is then gathered into a confined arena and
     * handed to the bridge, which validates it again. The view's memory must stay valid until this
     * returns; if another thread closes its arena during the gather, the call fails with
     * {@link NpuException.Code#INVALID_ARGUMENT}, the bridge is not called and the input keeps its
     * previous value (the ledger counts the gathered bytes as partial, see {@link TransferLedger}). After
     * this returns, the caller may change or release the view's memory. A low-level sequence that fails
     * part way must set every input again before {@link #submit()} (see {@link #run}).
     */
    public void setInput(String name, TensorView view) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(view, "view");
        String what = "set input " + name;
        TransferLedger.Direction in = TransferLedger.Direction.INPUT;
        TransferLedger.Route route = TransferLedger.Route.VIEW;
        ownedRun(what, () -> guard.run(session -> {
            long dense;
            try {
                checkBinding(what, inputSpec(what, name), view.type(), view.shape());
                view.requireReadable();
                dense = view.denseBytes();
                requireWithinBound(what, dense);
            } catch (RuntimeException e) {
                ledger.refused(name, in, route);
                throw e;
            }
            long staging = 0;
            CountingArena arena = new CountingArena();
            try (arena) {
                long[] shape = view.shape();
                MemorySegment dims = arena.allocate(JAVA_LONG, Math.max(1, shape.length));
                for (int d = 0; d < shape.length; d++) {
                    dims.setAtIndex(JAVA_LONG, d, shape[d]);
                }
                MemorySegment data = arena.allocate(Math.max(1, dense), 16);
                staging = data.byteSize();
                ledger.staged(name, in, route, dense, view.extentBytes(), staging);
                // A gather that fails is never followed by the native call: the binding keeps its value.
                callerMemory(what, name, in, route, dense, moved -> view.gatherTo(data, moved));
                bridge.check(bridge.sessionSetInput(session, arena.allocateFrom(name), view.type().code(),
                        shape.length, dims, data, dense), what);
                ledger.bridged(name, in, route, dense);
                ledger.completed(name, in, route);
            } finally {
                ledger.temporary(name, in, route, arena.requested() - staging);
            }
        }));
    }

    /**
     * Copies one output of the last completed run into a strided caller view (N2). Before any native
     * call the view must be writable ({@link TensorView#requireWritable()}), its dense payload
     * within the per-transfer limit of 2,147,483,639 bytes (else {@link NpuException.Code#UNSUPPORTED}),
     * and the name well formed ({@link NpuException.Code#INVALID_ARGUMENT}, see "Binding names" above) and
     * exactly a declared output ({@link NpuException.Code#NOT_FOUND}). The output's type and
     * shape must then equal the view's ({@link NpuException.Code#TYPE_MISMATCH},
     * {@link NpuException.Code#SHAPE_MISMATCH}).
     *
     * <p>The view is written only after the bridge's copy succeeded. Every failure before that first
     * write leaves it unchanged: a refused request, memory not usable when the call starts, a
     * descriptor mismatch and a failure of the bridge. The view's memory must stay valid until the
     * call returns. If another thread closes the view's arena while it is being written, the call fails
     * with {@link NpuException.Code#INVALID_ARGUMENT} and nothing is written after the close, but the
     * elements written before it are not undone: they are a prefix in row-major element order (a
     * row-major view is written by one bulk copy). The memory is then reachable only through another
     * segment over it, such as one a restricted method like {@link MemorySegment#reinterpret(long)}
     * made. The ledger counts such bytes as partial ({@link TransferLedger}). To recover, read the
     * output again into valid memory: the result stays unchanged until the next run. The thread's
     * interrupt status is not changed. The view's contents stay valid after later runs and after the
     * session and model close: they are the caller's memory.
     */
    public void readOutput(String name, TensorView destination) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(destination, "destination");
        String what = "read output " + name;
        TransferLedger.Direction out = TransferLedger.Direction.OUTPUT;
        TransferLedger.Route route = TransferLedger.Route.VIEW;
        ownedRun(what, () -> guard.run(session -> {
            try {
                destination.requireWritable();
                requireWithinBound(what, destination.denseBytes());
                outputSpec(what, name);
            } catch (RuntimeException e) {
                ledger.refused(name, out, route);
                throw e;
            }
            long staging = 0;
            CountingArena arena = new CountingArena();
            try (arena) {
                MemorySegment cName = arena.allocateFrom(name);
                long size;
                try {
                    MemorySegment type = arena.allocate(JAVA_INT);
                    MemorySegment rank = arena.allocate(JAVA_INT);
                    MemorySegment dims = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
                    MemorySegment byteCount = arena.allocate(JAVA_LONG);
                    bridge.check(bridge.sessionOutputDescriptor(session, cName, type, rank, dims, NativeBridge.MAX_RANK,
                            byteCount), "describe output " + name);
                    ScalarType actual = ScalarType.fromCode(type.get(JAVA_INT, 0));
                    if (actual != destination.type()) {
                        throw new NpuException(NpuException.Code.TYPE_MISMATCH,
                                what + ": the output is " + actual + ", the view is " + destination.type());
                    }
                    int r = rank.get(JAVA_INT, 0);
                    long[] shape = new long[Math.max(0, Math.min(r, NativeBridge.MAX_RANK))];
                    for (int d = 0; d < shape.length; d++) {
                        shape[d] = dims.getAtIndex(JAVA_LONG, d);
                    }
                    if (r != shape.length || !Arrays.equals(shape, destination.shape())) {
                        throw new NpuException(NpuException.Code.SHAPE_MISMATCH, what + ": the output has shape "
                                + Arrays.toString(shape) + " (rank " + r + "), the view "
                                + Arrays.toString(destination.shape()));
                    }
                    size = byteCount.get(JAVA_LONG, 0);
                    if (size != destination.denseBytes()) {
                        throw new NpuException(NpuException.Code.INVALID_ARGUMENT,
                                what + ": the output has " + size + " bytes, the view " + destination.denseBytes());
                    }
                } catch (RuntimeException e) {
                    ledger.refused(name, out, route);
                    throw e;
                }
                MemorySegment scratch = arena.allocate(Math.max(1, size), 16);
                staging = scratch.byteSize();
                ledger.staged(name, out, route, size, destination.extentBytes(), staging);
                bridge.check(bridge.sessionReadOutput(session, cName, scratch, size), what);
                ledger.bridged(name, out, route, size);
                // The first write to the caller's view: every refusal above leaves it unchanged.
                callerMemory(what, name, out, route, size, moved -> destination.scatterFrom(scratch, moved));
                ledger.completed(name, out, route);
            } finally {
                ledger.temporary(name, out, route, arena.requested() - staging);
            }
        }));
    }

    /**
     * The N2 per-transfer limit, 2,147,483,639 bytes (2^31 - 9): a policy of this library, applied
     * by Java to the dense payload of one transfer (element count times width), which is also the
     * size of its staging allocation. It applies to every route: a {@link Tensor} or a
     * {@link TensorView} input, a view or a heap read of an output. Where the payload is known from
     * the request (both inputs, and a view read, whose size is the view's) it is checked before any
     * native call. A heap read ({@link #output(String)}) does not know the size until the output's
     * descriptor is queried, so it is checked after that one descriptor call and before any staging
     * or read. The value is {@code Integer.MAX_VALUE - 8}, the array length the JDK's own
     * collections treat as the largest safe request (some JVMs reserve header words in an array).
     * It was chosen so the heap routes, which hold the payload in one Java array, and the view
     * routes share one bound.
     *
     * <p>It does not replace the other limits a transfer meets: the JVM's
     * array limit (a {@link Tensor} holds one byte array, so its route is bounded by that limit as
     * well); the capacity of a caller's {@link java.lang.foreign.MemorySegment}, which is a 64-bit
     * size and is not limited by this policy, so a view's strided extent may exceed it while its
     * dense payload does not; and the provider's storage, whose size the bridge reports but does not
     * bound. N2 has no aggregate session budget: each transfer is checked alone. The C ABI applies
     * only checked 64-bit arithmetic and the storage size, so larger transfers through caller-owned
     * native memory remain possible for a later gate, which this limit does not anticipate.
     */
    static final long MAX_TRANSFER_BYTES = Integer.MAX_VALUE - 8;

    /** Throws {@link NpuException.Code#UNSUPPORTED} when a dense payload exceeds {@link #MAX_TRANSFER_BYTES}. */
    static void requireWithinBound(String what, long bytes) {
        if (bytes > MAX_TRANSFER_BYTES) {
            throw new NpuException(NpuException.Code.UNSUPPORTED, what + ": " + bytes
                    + " bytes exceed the transfer bound of " + MAX_TRANSFER_BYTES + " bytes");
        }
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
     * result: no run can complete on this session while the call owns it. The name must be well
     * formed ({@link NpuException.Code#INVALID_ARGUMENT}) and exactly a declared output
     * ({@link NpuException.Code#NOT_FOUND}), checked before any native call (see "Binding names"
     * above). The output's size is known only from its descriptor, so a payload above the
     * per-transfer limit is {@link NpuException.Code#UNSUPPORTED} after that one descriptor call,
     * before anything is staged or read.
     */
    public Tensor output(String name) {
        Objects.requireNonNull(name, "name");
        TransferLedger.Direction out = TransferLedger.Direction.OUTPUT;
        TransferLedger.Route route = TransferLedger.Route.TENSOR;
        return owned("read output " + name, () -> guard.call(session -> {
            try {
                outputSpec("read output " + name, name);
            } catch (RuntimeException e) {
                ledger.refused(name, out, route);
                throw e;
            }
            long staging = 0;
            CountingArena arena = new CountingArena();
            try (arena) {
                MemorySegment cName = arena.allocateFrom(name);
                MemorySegment type = arena.allocate(JAVA_INT);
                long[] shape;
                long size;
                try {
                    MemorySegment rank = arena.allocate(JAVA_INT);
                    MemorySegment dims = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
                    MemorySegment byteCount = arena.allocate(JAVA_LONG);
                    bridge.check(bridge.sessionOutputDescriptor(session, cName, type, rank, dims, NativeBridge.MAX_RANK,
                            byteCount), "describe output " + name);
                    int r = rank.get(JAVA_INT, 0);
                    if (r < 0 || r > NativeBridge.MAX_RANK) {
                        throw new NpuException(NpuException.Code.UNSUPPORTED, name + " has rank " + r);
                    }
                    shape = new long[r];
                    for (int d = 0; d < r; d++) {
                        shape[d] = dims.getAtIndex(JAVA_LONG, d);
                    }
                    size = byteCount.get(JAVA_LONG, 0);
                    if (size < 0 || size > MAX_TRANSFER_BYTES) {
                        throw new NpuException(NpuException.Code.UNSUPPORTED, name + " has " + size
                                + " bytes; the per-transfer limit is " + MAX_TRANSFER_BYTES + " bytes");
                    }
                } catch (RuntimeException e) {
                    ledger.refused(name, out, route);
                    throw e;
                }
                MemorySegment scratch = arena.allocate(Math.max(1, size), 16);
                staging = scratch.byteSize();
                ledger.staged(name, out, route, size, size, staging);
                bridge.check(bridge.sessionReadOutput(session, cName, scratch, size), "read output " + name);
                ledger.bridged(name, out, route, size);
                byte[] bytes = scratch.asSlice(0, size).toArray(JAVA_BYTE);
                ledger.copied(name, out, route, size, size);
                ledger.completed(name, out, route);
                return Tensor.adopt(ScalarType.fromCode(type.get(JAVA_INT, 0)), shape, bytes);
            } finally {
                ledger.temporary(name, out, route, arena.requested() - staging);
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
     *       twice, a name containing U+0000 or an unpaired surrogate (see "Binding names" above;
     *       checked before undeclared names), a missing input, or a byte count that does not match
     *       the shape;
     *   <li>{@link NpuException.Code#NOT_FOUND} for a name that is not exactly one of the function's
     *       inputs;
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
            return execute(what, inputs, null);
        }));
    }

    /** Executes one complete stateless request on a model prepared from an inspected artifact.
     * A failed request returns an empty output map. Ownership and closed-session refusals throw
     * before an invocation starts. No previously completed result is returned for a failed call.
     */
    public Prediction predict(Map<String, Tensor> inputs) {
        return predict(inputs, Prediction.Profile.DEFAULT);
    }

    /** Selects the receipt's payload-fingerprint policy for this invocation only. */
    public Prediction predict(Map<String, Tensor> inputs, Prediction.Profile profile) {
        long entered = System.nanoTime();
        Objects.requireNonNull(profile, "profile");
        String what = "predict " + signature.name();
        return owned(what, () -> guard.call(held -> {
            var receipt = new Prediction.Receipt(this, profile, entered);
            var before = transferLedger().totals();
            Map<String, Tensor> results = Map.of();
            var status = NpuException.Code.OK;
            try {
                if (inputs == null) throw new NpuException(NpuException.Code.INVALID_ARGUMENT, "missing request");
                if (!signature.states().isEmpty()) throw new NpuException(NpuException.Code.UNSUPPORTED, "stateful function");
                results = execute(what, inputs, receipt);
                receipt.mark("complete");
            } catch (NpuException e) {
                status = e.code();
            }
            return receipt.finish(results, status, before, transferLedger().totals());
        }));
    }

    private Map<String, Tensor> execute(String what, Map<String, Tensor> inputs, Prediction.Receipt receipt) {
        Map<String, Tensor> request = snapshot(what, inputs);
        if (receipt != null) receipt.inputs(request, signature);
        validate(what, request);
        if (receipt != null) receipt.mark("binding");
        for (TensorSpec spec : signature.inputs()) {
            setInput(spec.name(), request.get(spec.name()));
        }
        if (receipt != null) receipt.mark("submit");
        submit();
        if (receipt != null) receipt.mark("await");
        await();
        if (receipt != null) receipt.mark("output");
        Map<String, Tensor> outputs = new LinkedHashMap<>();
        for (TensorSpec spec : signature.outputs()) {
            Tensor result = output(spec.name());
            if (receipt != null) checkBinding(spec.name(), spec, result.type(), result.shape());
            outputs.put(spec.name(), result);
        }
        return outputs;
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
            BindingNames.requireWellFormed(what, "input", name);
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
            long[] shape = tensor.shape();
            long elements = checkBinding(input, spec, tensor.type(), shape);
            long bytes = multiply(input, elements, tensor.type().byteSize());
            if (bytes != tensor.byteCount()) {
                throw new NpuException(NpuException.Code.INVALID_ARGUMENT,
                        input + " needs " + bytes + " bytes for shape " + Arrays.toString(shape) + ", got "
                                + tensor.byteCount());
            }
        }
    }

    /** The declared input named exactly {@code name} (see {@link BindingNames}). */
    private TensorSpec inputSpec(String what, String name) {
        return declared(what, name, "input", signature.inputs(), signature.outputs());
    }

    /** The declared output named exactly {@code name} (see {@link BindingNames}). */
    private TensorSpec outputSpec(String what, String name) {
        return declared(what, name, "output", signature.outputs(), signature.inputs());
    }

    private static TensorSpec declared(String what, String name, String kind, List<TensorSpec> specs,
                                       List<TensorSpec> otherDirection) {
        BindingNames.requireWellFormed(what, kind, name);
        for (TensorSpec spec : specs) {
            if (spec.name().equals(name)) {
                return spec;
            }
        }
        boolean other = otherDirection.stream().anyMatch(spec -> spec.name().equals(name));
        throw new NpuException(NpuException.Code.NOT_FOUND, what + ": the function has no " + kind + " " + name
                + (other ? " (it is declared in the other direction)" : "") + "; its " + kind + "s are "
                + specs.stream().map(TensorSpec::name).toList());
    }

    /**
     * The binding rules Java and the bridge both apply to an input (see docs/n2): the declared type
     * must be transferable and equal, the rank equal, every dimension positive and equal to a static
     * one. Returns the element count, checked.
     */
    static long checkBinding(String input, TensorSpec spec, ScalarType type, long[] shape) {
        if (spec.type() == ScalarType.OTHER) {
            throw new NpuException(NpuException.Code.UNSUPPORTED, input + " has a scalar type ABI 2 cannot transfer");
        }
        if (type != spec.type()) {
            throw new NpuException(NpuException.Code.TYPE_MISMATCH, input + " expects " + spec.type() + ", got " + type);
        }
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
        return elements;
    }

    /**
     * Java-side movements on this session so far, per binding, direction and route: staging
     * allocations, bytes copied between Java-managed memory and the staging arena, and heap
     * materializations. Cumulative, failed attempts included. The bridge's copies are in
     * {@link #reportJson()}. Does not take ownership.
     */
    public TransferLedger transferLedger() {
        return ledger.snapshot();
    }

    /**
     * One Java copy between a caller view and staging, booked as it went (finding B): the bytes of
     * its completed steps are counted even when it fails, and a failure after it began is counted
     * as interrupted. A caller arena closed, or a segment made inaccessible to this thread, during
     * the copy is {@link NpuException.Code#INVALID_ARGUMENT}. The thread's interrupt status is left as
     * it is.
     */
    private void callerMemory(String what, String name, TransferLedger.Direction direction,
                              TransferLedger.Route route, long dense,
                              java.util.function.Consumer<TensorView.Moved> copy) {
        TensorView.Moved moved = new TensorView.Moved();
        boolean finished = false;
        try {
            copy.accept(moved);
            finished = true;
        } catch (IllegalStateException | WrongThreadException e) {
            throw new NpuException(NpuException.Code.INVALID_ARGUMENT, what
                    + ": the caller's memory became inaccessible during the copy, after " + moved.bytes + " of "
                    + dense + " bytes in completed steps (" + e.getMessage() + ")", e);
        } finally {
            ledger.copied(name, direction, route, moved.bytes, 0);
            if (!finished) {
                ledger.interrupted(name, direction, route, moved.bytes);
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
