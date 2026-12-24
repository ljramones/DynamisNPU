package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Downcall handles for native/include/dynamis_npu.h, ABI 1.
 *
 * <p>The library is found through the {@value #LIBRARY_PROPERTY} system property, or else
 * extracted from the jar's {@code /native/macos-aarch64/} resource. A failing call's message
 * is read from {@code dnpu_error()} immediately, on the same thread.
 *
 * <p>This class is the runtime's only use of restricted FFM methods.
 */
@SuppressWarnings("restricted")
final class NativeBridge {

    static final int ABI = 1;
    static final int MAX_RANK = 8;
    static final String LIBRARY_PROPERTY = "dynamisnpu.native.library";

    static final int VALUE_INPUT = 0;
    static final int VALUE_OUTPUT = 1;
    static final int VALUE_STATE = 2;

    private static final int STATUS_BUFFER_TOO_SMALL = NpuException.Code.BUFFER_TOO_SMALL.status();

    private final Path libraryPath;
    private final MethodHandle abi;
    private final MethodHandle error;
    private final MethodHandle runtimeInfo;
    private final MethodHandle modelLoad;
    private final MethodHandle modelReport;
    private final MethodHandle modelFunctionCount;
    private final MethodHandle modelFunctionName;
    private final MethodHandle modelValueCount;
    private final MethodHandle modelValueName;
    private final MethodHandle modelValueDescriptor;
    private final MethodHandle modelRelease;
    private final MethodHandle sessionCreate;
    private final MethodHandle sessionSetInput;
    private final MethodHandle sessionSubmit;
    private final MethodHandle sessionWait;
    private final MethodHandle sessionOutputDescriptor;
    private final MethodHandle sessionReadOutput;
    private final MethodHandle sessionReport;
    private final MethodHandle sessionRelease;

    private static final class Holder {
        private static final NativeBridge INSTANCE;
        private static final NpuException FAILURE;

        static {
            NativeBridge bridge = null;
            NpuException failure = null;
            try {
                bridge = new NativeBridge(locateLibrary());
            } catch (NpuException e) {
                failure = e;
            } catch (RuntimeException | IOException | LinkageError e) {
                failure = new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE,
                        "cannot load the DynamisNPU native bridge: " + e, e);
            }
            INSTANCE = bridge;
            FAILURE = failure;
        }
    }

    static NativeBridge get() {
        if (Holder.INSTANCE == null) {
            throw Holder.FAILURE;
        }
        return Holder.INSTANCE;
    }

    static boolean isAvailable() {
        return Holder.INSTANCE != null;
    }

    private static Path locateLibrary() throws IOException {
        String configured = System.getProperty(LIBRARY_PROPERTY);
        if (configured != null && !configured.isBlank()) {
            Path path = Path.of(configured);
            if (!Files.isRegularFile(path)) {
                throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE,
                        LIBRARY_PROPERTY + " names a missing file: " + path);
            }
            return path;
        }
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "");
        if (!os.contains("mac") || !arch.equals("aarch64")) {
            throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE,
                    "the Core AI bridge needs macOS on Apple silicon; this is " + os + "/" + arch);
        }
        String resource = "/native/macos-aarch64/libdynamis_npu.dylib";
        try (InputStream in = NativeBridge.class.getResourceAsStream(resource)) {
            if (in == null) {
                throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE, "missing resource " + resource);
            }
            Path extracted = Files.createTempFile("dynamis_npu", ".dylib");
            extracted.toFile().deleteOnExit();
            Files.copy(in, extracted, StandardCopyOption.REPLACE_EXISTING);
            return extracted;
        }
    }

    private NativeBridge(Path libraryPath) {
        this.libraryPath = libraryPath;
        SymbolLookup symbols = SymbolLookup.libraryLookup(libraryPath, Arena.global());
        Linker linker = Linker.nativeLinker();
        abi = handle(linker, symbols, "dnpu_abi", FunctionDescriptor.of(JAVA_INT));
        error = handle(linker, symbols, "dnpu_error", FunctionDescriptor.of(ADDRESS));
        runtimeInfo = handle(linker, symbols, "dnpu_runtime_info",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS));
        modelLoad = handle(linker, symbols, "dnpu_model_load", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT));
        modelReport = handle(linker, symbols, "dnpu_model_report",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
        modelFunctionCount = handle(linker, symbols, "dnpu_model_function_count",
                FunctionDescriptor.of(JAVA_INT, ADDRESS));
        modelFunctionName = handle(linker, symbols, "dnpu_model_function_name",
                FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_INT));
        modelValueCount = handle(linker, symbols, "dnpu_model_value_count",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT));
        modelValueName = handle(linker, symbols, "dnpu_model_value_name",
                FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT));
        modelValueDescriptor = handle(linker, symbols, "dnpu_model_value_descriptor",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT));
        modelRelease = handle(linker, symbols, "dnpu_model_release", FunctionDescriptor.of(JAVA_INT, ADDRESS));
        sessionCreate = handle(linker, symbols, "dnpu_session_create",
                FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
        sessionSetInput = handle(linker, symbols, "dnpu_session_set_input",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG));
        sessionSubmit = handle(linker, symbols, "dnpu_session_submit", FunctionDescriptor.of(JAVA_INT, ADDRESS));
        sessionWait = handle(linker, symbols, "dnpu_session_wait",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG));
        sessionOutputDescriptor = handle(linker, symbols, "dnpu_session_output_descriptor",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT, ADDRESS));
        sessionReadOutput = handle(linker, symbols, "dnpu_session_read_output",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
        sessionReport = handle(linker, symbols, "dnpu_session_report",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
        sessionRelease = handle(linker, symbols, "dnpu_session_release", FunctionDescriptor.of(JAVA_INT, ADDRESS));

        int version = abi();
        if (version != ABI) {
            throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE,
                    "native bridge ABI " + version + " at " + libraryPath + "; this runtime requires ABI " + ABI);
        }
    }

    private static MethodHandle handle(Linker linker, SymbolLookup symbols, String name, FunctionDescriptor descriptor) {
        MemorySegment symbol = symbols.find(name).orElseThrow(() -> new NpuException(
                NpuException.Code.BRIDGE_UNAVAILABLE, "native bridge does not export " + name));
        return linker.downcallHandle(symbol, descriptor);
    }

    Path libraryPath() {
        return libraryPath;
    }

    // ---- error handling --------------------------------------------------------------------

    String lastError() {
        try {
            MemorySegment message = (MemorySegment) error.invokeExact();
            return message.equals(MemorySegment.NULL) ? "" : message.reinterpret(Long.MAX_VALUE).getString(0);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    void check(int status, String operation) {
        if (status != 0) {
            throw new NpuException(NpuException.Code.fromStatus(status), operation + ": " + lastError());
        }
    }

    MemorySegment checkHandle(MemorySegment handle, String operation) {
        if (handle.equals(MemorySegment.NULL)) {
            String message = lastError();
            throw new NpuException(codeFromMessage(message), operation + ": " + message);
        }
        return handle;
    }

    /**
     * Handle-returning calls report failure as NULL, so the code is not returned directly.
     * The bridge's messages are stable enough to classify the common cases.
     */
    private static NpuException.Code codeFromMessage(String message) {
        if (message.startsWith("unknown or released")) {
            return NpuException.Code.STATE;
        }
        if (message.startsWith("null ") || message.startsWith("unknown compute policy")
                || message.startsWith("handle is a")) {
            return NpuException.Code.INVALID_ARGUMENT;
        }
        if (message.contains("not available on this device")) {
            return NpuException.Code.UNAVAILABLE;
        }
        if (message.contains("' not found")) {
            return NpuException.Code.NOT_FOUND;
        }
        if (message.contains("was released")) {
            return NpuException.Code.STATE;
        }
        return NpuException.Code.LOAD_FAILED;
    }

    private static RuntimeException rethrow(Throwable t) {
        if (t instanceof RuntimeException r) {
            throw r;
        }
        if (t instanceof Error e) {
            throw e;
        }
        return new NpuException(NpuException.Code.UNKNOWN, "native call failed: " + t, t);
    }

    @FunctionalInterface
    interface ReportCall {
        int call(MemorySegment buffer, long capacity, MemorySegment length) throws Throwable;
    }

    /** Calls a sized JSON report function twice: once to size it, once to fill it. */
    String report(ReportCall call, String operation) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment length = arena.allocate(JAVA_LONG);
            int status = call.call(MemorySegment.NULL, 0, length);
            if (status != STATUS_BUFFER_TOO_SMALL) {
                check(status, operation);
            }
            long size = length.get(JAVA_LONG, 0);
            MemorySegment buffer = arena.allocate(Math.max(1, size));
            check(call.call(buffer, size, length), operation);
            return new String(buffer.asSlice(0, size).toArray(JAVA_BYTE), StandardCharsets.UTF_8);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    // ---- typed downcalls -------------------------------------------------------------------

    int abi() {
        try {
            return (int) abi.invokeExact();
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    String runtimeInfo() {
        return report((b, c, l) -> (int) runtimeInfo.invokeExact(b, c, l), "dnpu_runtime_info");
    }

    MemorySegment modelLoad(MemorySegment path, int policy) {
        try {
            return (MemorySegment) modelLoad.invokeExact(path, policy);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    String modelReport(MemorySegment model) {
        return report((b, c, l) -> (int) modelReport.invokeExact(model, b, c, l), "dnpu_model_report");
    }

    int modelFunctionCount(MemorySegment model) {
        try {
            return (int) modelFunctionCount.invokeExact(model);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    MemorySegment modelFunctionName(MemorySegment model, int index) {
        try {
            return (MemorySegment) modelFunctionName.invokeExact(model, index);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int modelValueCount(MemorySegment model, MemorySegment function, int kind) {
        try {
            return (int) modelValueCount.invokeExact(model, function, kind);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    MemorySegment modelValueName(MemorySegment model, MemorySegment function, int kind, int index) {
        try {
            return (MemorySegment) modelValueName.invokeExact(model, function, kind, index);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int modelValueDescriptor(MemorySegment model, MemorySegment function, int kind, MemorySegment name,
                             MemorySegment type, MemorySegment rank, MemorySegment shape, int maxRank) {
        try {
            return (int) modelValueDescriptor.invokeExact(model, function, kind, name, type, rank, shape, maxRank);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int modelRelease(MemorySegment model) {
        try {
            return (int) modelRelease.invokeExact(model);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    MemorySegment sessionCreate(MemorySegment model, MemorySegment function) {
        try {
            return (MemorySegment) sessionCreate.invokeExact(model, function);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionSetInput(MemorySegment session, MemorySegment name, int type, int rank, MemorySegment shape,
                        MemorySegment data, long byteCount) {
        try {
            return (int) sessionSetInput.invokeExact(session, name, type, rank, shape, data, byteCount);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionSubmit(MemorySegment session) {
        try {
            return (int) sessionSubmit.invokeExact(session);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionWait(MemorySegment session, long timeoutMs) {
        try {
            return (int) sessionWait.invokeExact(session, timeoutMs);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionOutputDescriptor(MemorySegment session, MemorySegment name, MemorySegment type, MemorySegment rank,
                                MemorySegment shape, int maxRank, MemorySegment byteCount) {
        try {
            return (int) sessionOutputDescriptor.invokeExact(session, name, type, rank, shape, maxRank, byteCount);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionReadOutput(MemorySegment session, MemorySegment name, MemorySegment destination, long capacity) {
        try {
            return (int) sessionReadOutput.invokeExact(session, name, destination, capacity);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    String sessionReport(MemorySegment session) {
        return report((b, c, l) -> (int) sessionReport.invokeExact(session, b, c, l), "dnpu_session_report");
    }

    int sessionRelease(MemorySegment session) {
        try {
            return (int) sessionRelease.invokeExact(session);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    static String readCString(MemorySegment pointer) {
        return pointer.reinterpret(Long.MAX_VALUE).getString(0);
    }
}
