package org.dynamisengine.npu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.LongAdder;
import org.dynamisengine.npu.internal.Json;

/**
 * Downcall handles for native/include/dynamis_npu.h, ABI 2.
 *
 * <p>Loading, in order, each failure typed and none of them fatal to the JVM:
 * <ol>
 *   <li>Platform: macOS {@value #MIN_MACOS_MAJOR} or later on arm64, else
 *       {@link NpuException.Code#UNSUPPORTED_PLATFORM}. Nothing native is touched first.</li>
 *   <li>Location and digest: the {@value #LIBRARY_PROPERTY} property, verified against
 *       {@value #DIGEST_PROPERTY} when that is set; otherwise the jar's
 *       {@code /native/macos-aarch64/} resource, extracted into a new owner-only directory and
 *       verified against the digest packaged beside it. A mismatch is
 *       {@link NpuException.Code#LIBRARY_REJECTED} and the library is never opened.</li>
 *   <li>Version: {@code dnpu_abi} is read before any other symbol is bound, then
 *       {@code dnpu_negotiate} confirms ABI {@value #ABI} and the required features; either
 *       failure is {@link NpuException.Code#ABI_MISMATCH}.</li>
 *   <li>Identity: the image the library reports as itself must be the file this runtime opened
 *       and digested, and must still digest the same; else LIBRARY_REJECTED. A test-hook build
 *       is refused unless {@value #TEST_HOOKS_PROPERTY} is true.</li>
 * </ol>
 *
 * <p>Every native function returns a status, which maps to {@link NpuException.Code} by number
 * alone. The message is read from {@code dnpu_error()} on the same thread, immediately after the
 * failing call; it only ever adds detail.
 *
 * <p>This class is the runtime's only use of restricted FFM methods, so native access can be
 * granted to this module alone ({@code --enable-native-access=org.dynamisengine.npu}).
 */
@SuppressWarnings("restricted")
final class NativeBridge {

    static final int ABI = 2;
    static final int MAX_RANK = 8;
    static final int MIN_MACOS_MAJOR = 27;
    static final String LIBRARY_PROPERTY = "dynamisnpu.native.library";
    static final String DIGEST_PROPERTY = "dynamisnpu.native.library.sha256";
    static final String TEST_HOOKS_PROPERTY = "dynamisnpu.test-hooks.allowed";
    static final String RESOURCE = "/native/macos-aarch64/libdynamis_npu.dylib";

    static final long FEATURE_STATUS_ON_EVERY_CALL = 1L;
    static final long FEATURE_GENERATION_HANDLES = 1L << 1;
    static final long FEATURE_CALL_LEASES = 1L << 2;
    static final long FEATURE_POLICY_REFUSAL = 1L << 3;
    static final long FEATURE_CHECKED_LAYOUT = 1L << 4;
    static final long FEATURE_LIBRARY_IDENTITY = 1L << 5;
    static final long FEATURE_TEST_HOOKS = 1L << 63;
    static final long REQUIRED_FEATURES = FEATURE_STATUS_ON_EVERY_CALL | FEATURE_GENERATION_HANDLES
            | FEATURE_CALL_LEASES | FEATURE_POLICY_REFUSAL | FEATURE_CHECKED_LAYOUT | FEATURE_LIBRARY_IDENTITY;

    static final int VALUE_INPUT = 0;
    static final int VALUE_OUTPUT = 1;
    static final int VALUE_STATE = 2;

    static final int STATUS_OK = 0;
    private static final int STATUS_BUFFER_TOO_SMALL = NpuException.Code.BUFFER_TOO_SMALL.status();

    private final BridgeIdentity identity;
    private final MethodHandle abi;
    private final MethodHandle error;
    private final MethodHandle runtimeInfo;
    private final MethodHandle modelOpen;
    private final MethodHandle modelReport;
    private final MethodHandle modelCountFunctions;
    private final MethodHandle modelGetFunctionName;
    private final MethodHandle modelCountValues;
    private final MethodHandle modelGetValueName;
    private final MethodHandle modelValueDescriptor;
    private final MethodHandle modelRelease;
    private final MethodHandle sessionOpen;
    private final MethodHandle sessionSetInput;
    private final MethodHandle sessionSubmit;
    private final MethodHandle sessionAwait;
    private final MethodHandle sessionOutputDescriptor;
    private final MethodHandle sessionReadOutput;
    private final MethodHandle sessionReport;
    private final MethodHandle sessionRelease;
    /**
     * Calls made into the transfer entry points (N2.3): tests compare them before and after a
     * refusal to show which side refused. Counting only; no behaviour depends on them.
     */
    private final LongAdder setInputCalls = new LongAdder();
    private final LongAdder outputDescriptorCalls = new LongAdder();
    private final LongAdder readOutputCalls = new LongAdder();

    private static final class Holder {
        private static final NativeBridge INSTANCE;
        private static final NpuException FAILURE;

        static {
            NativeBridge bridge = null;
            NpuException failure = null;
            try {
                bridge = load();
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
            throw new NpuException(Holder.FAILURE.code(), Holder.FAILURE.detail(), Holder.FAILURE);
        }
        return Holder.INSTANCE;
    }

    static boolean isAvailable() {
        return Holder.INSTANCE != null;
    }

    static Optional<NpuException> failure() {
        return Optional.ofNullable(Holder.FAILURE);
    }

    // ---- loading -----------------------------------------------------------------------------

    /** UNSUPPORTED_PLATFORM unless this is macOS 27 or later on arm64. Touches nothing native. */
    static void checkPlatform(String osName, String osArch, String osVersion) {
        String os = osName == null ? "" : osName.toLowerCase(Locale.ROOT);
        if (!os.startsWith("mac")) {
            throw new NpuException(NpuException.Code.UNSUPPORTED_PLATFORM,
                    "the Core AI bridge needs macOS on Apple silicon; this is " + osName + "/" + osArch);
        }
        if (!"aarch64".equals(osArch)) {
            throw new NpuException(NpuException.Code.UNSUPPORTED_PLATFORM,
                    "the Core AI bridge needs Apple silicon (aarch64); this is " + osArch);
        }
        int major = majorVersion(osVersion);
        if (major < MIN_MACOS_MAJOR) {
            throw new NpuException(NpuException.Code.UNSUPPORTED_PLATFORM,
                    "the Core AI bridge needs macOS " + MIN_MACOS_MAJOR + " or later; this is macOS " + osVersion);
        }
    }

    static int majorVersion(String version) {
        if (version == null) {
            return -1;
        }
        int end = 0;
        while (end < version.length() && Character.isDigit(version.charAt(end))) {
            end++;
        }
        try {
            return end == 0 ? -1 : Integer.parseInt(version.substring(0, end));
        } catch (NumberFormatException e) {
            return -1;
        }
    }

    private record Located(Path path, String sha256, boolean digestPinned, String source) {
    }

    private static NativeBridge load() throws IOException {
        checkPlatform(System.getProperty("os.name"), System.getProperty("os.arch"), System.getProperty("os.version"));
        Located located = locate();
        return new NativeBridge(located);
    }

    private static Located locate() throws IOException {
        String configured = System.getProperty(LIBRARY_PROPERTY);
        if (configured != null && !configured.isBlank()) {
            Path path = Path.of(configured).toAbsolutePath();
            if (!Files.isRegularFile(path)) {
                throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE,
                        LIBRARY_PROPERTY + " names a missing file: " + path);
            }
            String actual = sha256(path);
            String expected = System.getProperty(DIGEST_PROPERTY);
            boolean pinned = expected != null && !expected.isBlank();
            if (pinned && !expected.trim().equalsIgnoreCase(actual)) {
                throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                        path + " has sha256 " + actual + "; " + DIGEST_PROPERTY + " expects " + expected.trim());
            }
            return new Located(path, actual, pinned, "property");
        }
        String expected = packagedDigest();
        Path directory = Files.createTempDirectory("dynamis_npu",
                PosixFilePermissions.asFileAttribute(PosixFilePermissions.fromString("rwx------")));
        Path extracted = directory.resolve("libdynamis_npu.dylib");
        directory.toFile().deleteOnExit();
        extracted.toFile().deleteOnExit();
        String actual;
        try (InputStream in = NativeBridge.class.getResourceAsStream(RESOURCE)) {
            if (in == null) {
                throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE, "missing resource " + RESOURCE);
            }
            MessageDigest digest = sha256Digest();
            try (DigestInputStream digesting = new DigestInputStream(in, digest);
                 OutputStream out = Files.newOutputStream(extracted)) {
                digesting.transferTo(out);
            }
            actual = HexFormat.of().formatHex(digest.digest());
        }
        if (!actual.equalsIgnoreCase(expected)) {
            Files.deleteIfExists(extracted);
            throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                    RESOURCE + " has sha256 " + actual + "; the packaged digest is " + expected);
        }
        if (!extracted.toFile().setReadOnly()) {
            throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE, "cannot make " + extracted + " read-only");
        }
        return new Located(extracted, actual, true, "resource");
    }

    private static String packagedDigest() throws IOException {
        try (InputStream in = NativeBridge.class.getResourceAsStream(RESOURCE + ".sha256")) {
            if (in == null) {
                throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                        "missing resource " + RESOURCE + ".sha256: the packaged library cannot be verified");
            }
            String text = new String(in.readNBytes(256), StandardCharsets.US_ASCII).trim();
            String hex = text.split("\\s+", 2)[0];
            if (!hex.matches("[0-9a-fA-F]{64}")) {
                throw new NpuException(NpuException.Code.LIBRARY_REJECTED, RESOURCE + ".sha256 is not a sha256 digest");
            }
            return hex;
        }
    }

    static String sha256(Path path) throws IOException {
        MessageDigest digest = sha256Digest();
        try (InputStream in = new DigestInputStream(Files.newInputStream(path), digest)) {
            in.transferTo(OutputStream.nullOutputStream());
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static MessageDigest sha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private NativeBridge(Located located) throws IOException {
        Path libraryPath = located.path();
        SymbolLookup symbols;
        try {
            symbols = SymbolLookup.libraryLookup(libraryPath, Arena.global());
        } catch (IllegalArgumentException e) {
            throw new NpuException(NpuException.Code.BRIDGE_UNAVAILABLE,
                    "cannot open " + libraryPath + ": " + e.getMessage(), e);
        }
        Linker linker = Linker.nativeLinker();

        // The version is read before anything else is bound, so an ABI 1 library (whose other
        // signatures differ) is reported as a mismatch, not as a missing or misbound symbol.
        MemorySegment abiSymbol = symbols.find("dnpu_abi").orElseThrow(() -> new NpuException(
                NpuException.Code.BRIDGE_UNAVAILABLE, libraryPath + " is not a DynamisNPU bridge (no dnpu_abi)"));
        abi = linker.downcallHandle(abiSymbol, FunctionDescriptor.of(JAVA_INT));
        int version = abi();
        if (version != ABI) {
            throw new NpuException(NpuException.Code.ABI_MISMATCH,
                    "native bridge ABI " + Integer.toUnsignedString(version) + " at " + libraryPath
                            + "; this runtime requires ABI " + ABI);
        }
        error = bind(linker, symbols, "dnpu_error", FunctionDescriptor.of(ADDRESS));
        MethodHandle negotiate = bind(linker, symbols, "dnpu_negotiate",
                FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_LONG, ADDRESS, ADDRESS));
        long features;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment libraryAbi = arena.allocate(JAVA_INT);
            MemorySegment libraryFeatures = arena.allocate(JAVA_LONG);
            int status = (int) negotiate.invokeExact(ABI, REQUIRED_FEATURES, libraryAbi, libraryFeatures);
            if (status != STATUS_OK) {
                throw new NpuException(NpuException.Code.ABI_MISMATCH,
                        "negotiation with " + libraryPath + " failed: " + lastError());
            }
            features = libraryFeatures.get(JAVA_LONG, 0);
        } catch (NpuException e) {
            throw e;
        } catch (Throwable t) {
            throw rethrow(t);
        }
        if ((features & FEATURE_TEST_HOOKS) != 0 && !Boolean.getBoolean(TEST_HOOKS_PROPERTY)) {
            throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                    libraryPath + " is a test-hook build; it is accepted only when " + TEST_HOOKS_PROPERTY + "=true");
        }

        runtimeInfo = bind(linker, symbols, "dnpu_runtime_info",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS));
        modelOpen = bind(linker, symbols, "dnpu_model_open",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
        modelReport = bind(linker, symbols, "dnpu_model_report",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
        modelCountFunctions = bind(linker, symbols, "dnpu_model_count_functions",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS));
        modelGetFunctionName = bind(linker, symbols, "dnpu_model_get_function_name",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, ADDRESS));
        modelCountValues = bind(linker, symbols, "dnpu_model_count_values",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, ADDRESS));
        modelGetValueName = bind(linker, symbols, "dnpu_model_get_value_name",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, ADDRESS));
        modelValueDescriptor = bind(linker, symbols, "dnpu_model_value_descriptor",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT));
        modelRelease = bind(linker, symbols, "dnpu_model_release", FunctionDescriptor.of(JAVA_INT, ADDRESS));
        sessionOpen = bind(linker, symbols, "dnpu_session_open",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS));
        sessionSetInput = bind(linker, symbols, "dnpu_session_set_input",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG));
        sessionSubmit = bind(linker, symbols, "dnpu_session_submit", FunctionDescriptor.of(JAVA_INT, ADDRESS));
        sessionAwait = bind(linker, symbols, "dnpu_session_await",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS));
        sessionOutputDescriptor = bind(linker, symbols, "dnpu_session_output_descriptor",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT, ADDRESS));
        sessionReadOutput = bind(linker, symbols, "dnpu_session_read_output",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
        sessionReport = bind(linker, symbols, "dnpu_session_report",
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS));
        sessionRelease = bind(linker, symbols, "dnpu_session_release", FunctionDescriptor.of(JAVA_INT, ADDRESS));

        // Identity: the image that answers must be the file opened and digested here.
        Map<String, Object> facts = Json.parseObject(runtimeInfo());
        Object reported = facts.get("library_path");
        if (!(reported instanceof String reportedPath)) {
            throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                    libraryPath + " does not report its own image path");
        }
        Path opened = libraryPath.toRealPath();
        Path answering;
        try {
            answering = Path.of(reportedPath).toRealPath();
        } catch (IOException | RuntimeException e) {
            throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                    "opened " + opened + " but the bridge answering is " + reportedPath + ", which is not a file here");
        }
        if (!opened.equals(answering)) {
            throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                    "opened " + opened + " but the bridge answering is " + answering);
        }
        String after = sha256(libraryPath);
        if (!after.equalsIgnoreCase(located.sha256())) {
            throw new NpuException(NpuException.Code.LIBRARY_REJECTED,
                    libraryPath + " changed while it was being loaded (sha256 " + located.sha256() + " then " + after + ")");
        }
        Object reportedAbi = facts.get("abi");
        if (!(reportedAbi instanceof Number n) || n.intValue() != ABI) {
            throw new NpuException(NpuException.Code.ABI_MISMATCH, "runtime info reports ABI " + reportedAbi);
        }
        identity = new BridgeIdentity(opened, located.sha256(), located.digestPinned(), located.source(), ABI,
                features, featureNames(facts.get("features")));
    }

    private static List<String> featureNames(Object value) {
        return value instanceof List<?> list ? list.stream().map(String::valueOf).toList() : List.of();
    }

    private static MethodHandle bind(Linker linker, SymbolLookup symbols, String name, FunctionDescriptor descriptor) {
        MemorySegment symbol = symbols.find(name).orElseThrow(() -> new NpuException(
                NpuException.Code.ABI_MISMATCH, "native bridge reports ABI " + ABI + " but does not export " + name));
        return linker.downcallHandle(symbol, descriptor);
    }

    BridgeIdentity identity() {
        return identity;
    }

    Path libraryPath() {
        return identity.path();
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

    /** Throws the typed failure for a non-zero status. The code comes from the status alone. */
    void check(int status, String operation) {
        if (status != STATUS_OK) {
            throw new NpuException(NpuException.Code.fromStatus(status), operation + ": " + lastError());
        }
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

    /** Calls a sized JSON report function: once to size it, then to fill it. */
    String report(ReportCall call, String operation) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment length = arena.allocate(JAVA_LONG);
            for (int attempt = 0; attempt < 4; attempt++) {
                int status = call.call(MemorySegment.NULL, 0, length);
                if (status != STATUS_BUFFER_TOO_SMALL) {
                    check(status, operation);
                }
                long size = length.get(JAVA_LONG, 0);
                if (size < 0 || size > Integer.MAX_VALUE - 8) {
                    throw new NpuException(NpuException.Code.UNSUPPORTED, operation + ": report of " + size + " bytes");
                }
                MemorySegment buffer = arena.allocate(Math.max(1, size));
                status = call.call(buffer, size, length);
                if (status == STATUS_BUFFER_TOO_SMALL) {
                    continue;   // the report grew between the two calls
                }
                check(status, operation);
                long written = length.get(JAVA_LONG, 0);
                return new String(buffer.asSlice(0, Math.min(size, written)).toArray(JAVA_BYTE), StandardCharsets.UTF_8);
            }
            throw new NpuException(NpuException.Code.BUSY, operation + ": report kept growing");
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

    int modelOpen(MemorySegment path, int policy, MemorySegment out) {
        try {
            return (int) modelOpen.invokeExact(path, policy, out);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    String modelReport(MemorySegment model) {
        return report((b, c, l) -> (int) modelReport.invokeExact(model, b, c, l), "dnpu_model_report");
    }

    int modelCountFunctions(MemorySegment model, MemorySegment count) {
        try {
            return (int) modelCountFunctions.invokeExact(model, count);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int modelGetFunctionName(MemorySegment model, int index, MemorySegment name) {
        try {
            return (int) modelGetFunctionName.invokeExact(model, index, name);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int modelCountValues(MemorySegment model, MemorySegment function, int kind, MemorySegment count) {
        try {
            return (int) modelCountValues.invokeExact(model, function, kind, count);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int modelGetValueName(MemorySegment model, MemorySegment function, int kind, int index, MemorySegment name) {
        try {
            return (int) modelGetValueName.invokeExact(model, function, kind, index, name);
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

    int sessionOpen(MemorySegment model, MemorySegment function, MemorySegment out) {
        try {
            return (int) sessionOpen.invokeExact(model, function, out);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionSetInput(MemorySegment session, MemorySegment name, int type, int rank, MemorySegment shape,
                        MemorySegment data, long byteCount) {
        setInputCalls.increment();
        try {
            return (int) sessionSetInput.invokeExact(session, name, type, rank, shape, data, byteCount);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    /** {set_input, output_descriptor, read_output} calls made through this bridge so far. */
    long[] transferCalls() {
        return new long[] {setInputCalls.sum(), outputDescriptorCalls.sum(), readOutputCalls.sum()};
    }

    int sessionSubmit(MemorySegment session) {
        try {
            return (int) sessionSubmit.invokeExact(session);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionAwait(MemorySegment session, long timeoutMs, MemorySegment completed) {
        try {
            return (int) sessionAwait.invokeExact(session, timeoutMs, completed);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionOutputDescriptor(MemorySegment session, MemorySegment name, MemorySegment type, MemorySegment rank,
                                MemorySegment shape, int maxRank, MemorySegment byteCount) {
        outputDescriptorCalls.increment();
        try {
            return (int) sessionOutputDescriptor.invokeExact(session, name, type, rank, shape, maxRank, byteCount);
        } catch (Throwable t) {
            throw rethrow(t);
        }
    }

    int sessionReadOutput(MemorySegment session, MemorySegment name, MemorySegment destination, long capacity) {
        readOutputCalls.increment();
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

    /** A C string owned by the native model (valid until the model is released). */
    static String readCString(MemorySegment pointer) {
        if (pointer.equals(MemorySegment.NULL)) {
            throw new NpuException(NpuException.Code.STATE, "native bridge returned a null name");
        }
        return pointer.reinterpret(Long.MAX_VALUE).getString(0);
    }
}
