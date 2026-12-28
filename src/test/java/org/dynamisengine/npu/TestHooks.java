package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.lang.reflect.Field;
import java.nio.file.Path;

/**
 * The test-only entry points of libdynamis_npu_testhooks (tests/dynamis_npu_test_hooks.h).
 * Synthetic models load no Core AI model; every other call goes through the production
 * runtime and the real exported bridge functions.
 */
@SuppressWarnings("restricted")
final class TestHooks {

    static final int SESSION_OPEN_BEFORE_REGISTER = 1;
    static final int SET_INPUT_BEFORE_WRITE = 2;
    static final int RUN_BEGIN = 3;
    /** Inside dnpu_session_read_output, before it snapshots the result. */
    static final int READ_OUTPUT_BEGIN = 4;
    /** Inside dnpu_session_read_output, after the copy and before it is accounted. */
    static final int READ_OUTPUT_BEFORE_ACCOUNT = 5;

    static final int FLAG_FAIL_SESSION_OPEN = 2;
    static final int FLAG_FAIL_RUN = 4;
    /** Two float32 inputs, "x" and "w", of the same shape; y = x + w. */
    static final int FLAG_TWO_INPUTS = 8;

    private static final MethodHandle MODEL_OPEN;
    private static final MethodHandle ARM;
    private static final MethodHandle AWAIT_PARKED;
    private static final MethodHandle RELEASE;
    private static final MethodHandle CENSUS;
    private static final MethodHandle COUNTERS;
    private static final MethodHandle FAIL_NEXT_INPUT_WRITE;
    private static final MethodHandle TRANSPORT_OPEN;
    private static final MethodHandle TRANSPORT_COUNTERS;
    private static final MethodHandle INJECT_OUTPUT;
    private static final MethodHandle ARRAY_LAYOUT;
    private static final MethodHandle SWAP_NEXT_OUTPUTS;
    private static final MethodHandle INPUT_STORAGE;
    private static final MethodHandle INPUT_LOGICAL;
    private static final MethodHandle PLANT_FAULT;
    private static final MethodHandle CLEAR_FAULTS;

    static final int FAULT_AXIS = 1;
    static final int FAULT_BINDING = 2;
    static final int FAULT_STRIDE_UNIT = 3;
    static final int FAULT_BYTE_ORDER = 4;
    static final int FAULT_OFFSET = 5;
    static final int FAULT_TRUNCATION = 6;
    static final int FAULT_REFUSE_AFTER_ALLOCATION = 7;
    static final int FAULT_INPUT = 0;
    static final int FAULT_OUTPUT = 1;
    /** The byte the transport model fills fresh storage with. */
    static final byte CANARY = (byte) 0xA5;
    /** Transport-model type code for a type ABI 2 cannot transfer (Core AI float64). */
    static final int TYPE_UNTRANSFERABLE = -1;

    static {
        SymbolLookup lib = SymbolLookup.libraryLookup(NpuRuntime.libraryPath(), Arena.global());
        Linker linker = Linker.nativeLinker();
        MODEL_OPEN = linker.downcallHandle(lib.find("dnpu_test_model_open").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
        ARM = linker.downcallHandle(lib.find("dnpu_test_arm").orElseThrow(), FunctionDescriptor.of(JAVA_INT, JAVA_INT));
        AWAIT_PARKED = linker.downcallHandle(lib.find("dnpu_test_await_parked").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_LONG));
        RELEASE = linker.downcallHandle(lib.find("dnpu_test_release").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, JAVA_INT));
        CENSUS = linker.downcallHandle(lib.find("dnpu_test_census").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        COUNTERS = linker.downcallHandle(lib.find("dnpu_test_model_counters").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
        FAIL_NEXT_INPUT_WRITE = linker.downcallHandle(lib.find("dnpu_test_fail_next_input_write").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        TRANSPORT_OPEN = linker.downcallHandle(lib.find("dnpu_test_transport_model_open").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        TRANSPORT_COUNTERS = linker.downcallHandle(lib.find("dnpu_test_transport_counters").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
        INJECT_OUTPUT = linker.downcallHandle(lib.find("dnpu_test_inject_output").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT,
                        ADDRESS, JAVA_LONG));
        ARRAY_LAYOUT = linker.downcallHandle(lib.find("dnpu_test_array_layout").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
        SWAP_NEXT_OUTPUTS = linker.downcallHandle(lib.find("dnpu_test_swap_next_outputs").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
        INPUT_STORAGE = linker.downcallHandle(lib.find("dnpu_test_input_storage").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS, JAVA_INT, ADDRESS,
                        ADDRESS));
        INPUT_LOGICAL = linker.downcallHandle(lib.find("dnpu_test_input_logical").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
        PLANT_FAULT = linker.downcallHandle(lib.find("dnpu_test_plant_fault").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS));
        CLEAR_FAULTS = linker.downcallHandle(lib.find("dnpu_test_clear_faults").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS));
    }

    private TestHooks() {
    }

    /** A synthetic model: function "main" copies float32 input "x" of {@code shape} to output "y". */
    static NpuModel model(int flags, long... shape) {
        NativeBridge bridge = NativeBridge.get();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dims = arena.allocate(JAVA_LONG, Math.max(1, shape.length));
            for (int i = 0; i < shape.length; i++) {
                dims.setAtIndex(JAVA_LONG, i, shape[i]);
            }
            MemorySegment out = arena.allocate(ADDRESS);
            bridge.check((int) MODEL_OPEN.invokeExact(shape.length, dims, flags, out), "dnpu_test_model_open");
            MemorySegment handle = out.get(ADDRESS, 0);
            try {
                return new NpuModel(bridge, handle, Path.of("synthetic.aimodel"), ComputePolicy.CPU_ONLY, "synthetic-test-only");
            } catch (RuntimeException e) {
                bridge.modelRelease(handle);
                throw e;
            }
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    static void arm(int point) {
        call(() -> (int) ARM.invokeExact(point));
    }

    /** True once a thread is parked at the point; false after {@code timeoutMs}. */
    static boolean awaitParked(int point, long timeoutMs) {
        try {
            return (int) AWAIT_PARKED.invokeExact(point, timeoutMs) == 0;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    static void release(int point) {
        call(() -> (int) RELEASE.invokeExact(point));
    }

    /** {live handles, leases held} across the whole native handle table. */
    static long[] census() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment live = arena.allocate(JAVA_LONG);
            MemorySegment leases = arena.allocate(JAVA_LONG);
            int status = (int) CENSUS.invokeExact(live, leases);
            if (status != 0) {
                throw new IllegalStateException("census status " + status);
            }
            return new long[] {live.get(JAVA_LONG, 0), leases.get(JAVA_LONG, 0)};
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    /**
     * {input writes, backend runs} of a synthetic model so far: native allocations by
     * dnpu_session_set_input, and runs that reached the backend, across all its sessions.
     */
    static long[] counters(NpuModel model) {
        return guardOf(model).call(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment writes = arena.allocate(JAVA_LONG);
                MemorySegment runs = arena.allocate(JAVA_LONG);
                int status = (int) COUNTERS.invokeExact(handle, writes, runs);
                if (status != 0) {
                    throw new IllegalStateException("counters status " + status);
                }
                return new long[] {writes.get(JAVA_LONG, 0), runs.get(JAVA_LONG, 0)};
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw new IllegalStateException(t);
            }
        });
    }

    /** The next native write of {@code input} on this synthetic model fails with UNSUPPORTED, before writing. */
    static void failNextInputWrite(NpuModel model, String input) {
        guardOf(model).run(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment name = arena.allocateFrom(input);
                call(() -> (int) FAIL_NEXT_INPUT_WRITE.invokeExact(handle, name));
            }
        });
    }

    /** The model's handle guard, read by reflection (test-only), so a test call holds the handle open. */
    private static HandleGuard guardOf(NpuModel model) {
        return guardField(NpuModel.class, model);
    }

    /** The session's handle guard, read by reflection (test-only). */
    static HandleGuard guardOf(NpuSession session) {
        return guardField(NpuSession.class, session);
    }

    private static HandleGuard guardField(Class<?> type, Object owner) {
        try {
            Field guard = type.getDeclaredField("guard");
            guard.setAccessible(true);
            return (HandleGuard) guard.get(owner);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    // ---- N2 transport hooks ----

    /** A transport model from a JSON spec (see native/tests/dynamis_npu_test_hooks.h). */
    static NpuModel transportModel(String specJson) {
        NativeBridge bridge = NativeBridge.get();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(ADDRESS);
            bridge.check((int) TRANSPORT_OPEN.invokeExact(arena.allocateFrom(specJson), out), "dnpu_test_transport_model_open");
            MemorySegment handle = out.get(ADDRESS, 0);
            try {
                return new NpuModel(bridge, handle, Path.of("transport.aimodel"), ComputePolicy.CPU_ONLY);
            } catch (RuntimeException e) {
                bridge.modelRelease(handle);
                throw e;
            }
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }

    /** {input writes, backend runs} of a transport model. */
    static long[] transportCounters(NpuModel model) {
        return guardOf(model).call(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment writes = arena.allocate(JAVA_LONG);
                MemorySegment runs = arena.allocate(JAVA_LONG);
                int status = (int) TRANSPORT_COUNTERS.invokeExact(handle, writes, runs);
                if (status != 0) {
                    throw new IllegalStateException("transport counters status " + status);
                }
                return new long[] {writes.get(JAVA_LONG, 0), runs.get(JAVA_LONG, 0)};
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw new IllegalStateException(t);
            }
        });
    }

    /**
     * The next run returns, for output {@code name}, an NDArray of type code {@code type}, {@code shape}
     * and element strides {@code elementStrides} (null: Core AI's default), interleaved when
     * {@code interleaveFactor > 0}, whose storage begins with {@code storage}.
     */
    static void injectOutput(NpuModel model, String name, int type, long[] shape, long[] elementStrides,
                             int interleaveDimension, int interleaveFactor, byte[] storage) {
        guardOf(model).run(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment dims = longs(arena, shape);
                MemorySegment strides = elementStrides == null ? MemorySegment.NULL : longs(arena, elementStrides);
                MemorySegment bytes = arena.allocate(Math.max(1, storage.length), 16);
                MemorySegment.copy(storage, 0, bytes, JAVA_BYTE, 0, storage.length);
                call(() -> (int) INJECT_OUTPUT.invokeExact(handle, arena.allocateFrom(name), type, shape.length, dims,
                        strides, interleaveDimension, interleaveFactor, bytes, (long) storage.length));
            }
        });
    }

    /** Element strides and storage size of an NDArray Core AI allocates for these arguments. */
    record ArrayLayout(long[] elementStrides, long storageBytes) {
    }

    static ArrayLayout arrayLayout(int type, long[] shape, long[] elementStrides) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dims = longs(arena, shape);
            MemorySegment strides = elementStrides == null ? MemorySegment.NULL : longs(arena, elementStrides);
            MemorySegment out = arena.allocate(JAVA_LONG, Math.max(1, shape.length));
            MemorySegment storage = arena.allocate(JAVA_LONG);
            call(() -> (int) ARRAY_LAYOUT.invokeExact(type, shape.length, dims, strides, out, storage));
            long[] st = new long[shape.length];
            for (int d = 0; d < st.length; d++) {
                st[d] = out.getAtIndex(JAVA_LONG, d);
            }
            return new ArrayLayout(st, storage.get(JAVA_LONG, 0));
        }
    }

    static void swapNextOutputs(NpuModel model, String a, String b) {
        guardOf(model).run(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                call(() -> (int) SWAP_NEXT_OUTPUTS.invokeExact(handle, arena.allocateFrom(a), arena.allocateFrom(b)));
            }
        });
    }

    /** The raw storage of a session's current input NDArray, as the bridge left it. */
    record InputStorage(byte[] bytes, long[] elementStrides, boolean interleaved) {
    }

    static InputStorage inputStorage(NpuSession session, String name) {
        return guardOf(session).call(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment cName = arena.allocateFrom(name);
                MemorySegment size = arena.allocate(JAVA_LONG);
                MemorySegment strides = arena.allocate(JAVA_LONG, NativeBridge.MAX_RANK);
                MemorySegment rank = arena.allocate(JAVA_INT);
                MemorySegment interleaved = arena.allocate(JAVA_INT);
                // First call with capacity 0 learns the storage size (BUFFER_TOO_SMALL), the second copies.
                int status = (int) INPUT_STORAGE.invokeExact(handle, cName, MemorySegment.NULL, 0L, size, strides,
                        NativeBridge.MAX_RANK, rank, interleaved);
                long bytes = size.get(JAVA_LONG, 0);
                if (status != 0 && status != NpuException.Code.BUFFER_TOO_SMALL.status()) {
                    throw new IllegalStateException("input storage status " + status);
                }
                MemorySegment buffer = arena.allocate(Math.max(1, bytes), 16);
                status = (int) INPUT_STORAGE.invokeExact(handle, cName, buffer, bytes, size, strides,
                        NativeBridge.MAX_RANK, rank, interleaved);
                if (status != 0) {
                    throw new IllegalStateException("input storage status " + status);
                }
                long[] st = new long[rank.get(JAVA_INT, 0)];
                for (int d = 0; d < st.length; d++) {
                    st[d] = strides.getAtIndex(JAVA_LONG, d);
                }
                return new InputStorage(buffer.asSlice(0, bytes).toArray(JAVA_BYTE), st, interleaved.get(JAVA_INT, 0) != 0);
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw new IllegalStateException(t);
            }
        });
    }

    /** The session's current input read element by element through Core AI's own addressing (dense, row-major). */
    static byte[] inputLogical(NpuSession session, String name, long denseBytes) {
        return guardOf(session).call(handle -> {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment buffer = arena.allocate(Math.max(1, denseBytes), 16);
                MemorySegment written = arena.allocate(JAVA_LONG);
                int status = (int) INPUT_LOGICAL.invokeExact(handle, arena.allocateFrom(name), buffer, denseBytes, written);
                if (status != 0) {
                    throw new IllegalStateException("input logical status " + status + ": " + NativeBridge.get().lastError());
                }
                return buffer.asSlice(0, written.get(JAVA_LONG, 0)).toArray(JAVA_BYTE);
            } catch (RuntimeException | Error e) {
                throw e;
            } catch (Throwable t) {
                throw new IllegalStateException(t);
            }
        });
    }

    /** Plants a one-shot transfer fault (see FaultKind in TransportHooks.swift). */
    static void plantFault(int kind, int direction, String name, String other) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment o = other == null ? MemorySegment.NULL : arena.allocateFrom(other);
            call(() -> (int) PLANT_FAULT.invokeExact(kind, direction, arena.allocateFrom(name), o));
        }
    }

    /** Removes every planted fault; returns how many were never applied. */
    static int clearFaults() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment remaining = arena.allocate(JAVA_INT);
            call(() -> (int) CLEAR_FAULTS.invokeExact(remaining));
            return remaining.get(JAVA_INT, 0);
        }
    }

    private static MemorySegment longs(Arena arena, long[] values) {
        MemorySegment out = arena.allocate(JAVA_LONG, Math.max(1, values.length));
        for (int i = 0; i < values.length; i++) {
            out.setAtIndex(JAVA_LONG, i, values[i]);
        }
        return out;
    }

    @FunctionalInterface
    private interface StatusCall {
        int call() throws Throwable;
    }

    private static void call(StatusCall c) {
        try {
            int status = c.call();
            if (status != 0) {
                throw new IllegalStateException("test hook status " + status);
            }
        } catch (RuntimeException | Error e) {
            throw e;
        } catch (Throwable t) {
            throw new IllegalStateException(t);
        }
    }
}
