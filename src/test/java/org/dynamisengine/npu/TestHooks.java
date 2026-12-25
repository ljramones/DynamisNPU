package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.ADDRESS;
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
                return new NpuModel(bridge, handle, Path.of("synthetic.aimodel"), ComputePolicy.CPU_ONLY);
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
        try {
            Field guard = NpuModel.class.getDeclaredField("guard");
            guard.setAccessible(true);
            return (HandleGuard) guard.get(model);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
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
