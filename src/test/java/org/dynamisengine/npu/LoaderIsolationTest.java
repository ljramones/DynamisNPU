package org.dynamisengine.npu;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * N1.3 failure containment, each case in its own JVM: missing library, unsupported platform,
 * ABI mismatch (older, newer, missing features), not a bridge, impostor identity, tampered
 * library, and an unapproved test-hook build. Each child must report the expected typed code,
 * remain usable, and exit normally. No case loads a model.
 */
class LoaderIsolationTest {

    private static Path tools;
    private static Path production;

    @BeforeAll
    static void locate() {
        tools = Path.of(System.getProperty("dynamisnpu.native.tools", "target/native-tools"));
        production = Path.of(System.getProperty("dynamisnpu.native.library.production",
                System.getProperty("dynamisnpu.native.library", "")));
        boolean present = Files.isDirectory(tools.resolve("stubs")) && Files.isRegularFile(production);
        if (!present && Fixture.bridgeExpected()) {
            fail("native tools expected but missing: " + tools + ", " + production);
        }
        assumeTrue(present, "native tools not built on this host");
    }

    record Outcome(int exit, Map<String, String> result, String detail, String second, String usable, String log) {
    }

    private static Outcome probe(String... properties) throws IOException, InterruptedException {
        String java = ProcessHandle.current().info().command().orElse("java");
        List<String> command = new ArrayList<>(List.of(java, "--enable-native-access=ALL-UNNAMED"));
        for (String p : properties) {
            command.add("-D" + p);
        }
        command.addAll(List.of("-cp", System.getProperty("java.class.path"), LoaderProbe.class.getName()));
        Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
        String log = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        if (!process.waitFor(60, TimeUnit.SECONDS)) {
            process.destroyForcibly();
            fail("probe timed out: " + log);
        }
        Map<String, String> result = new TreeMap<>();
        String detail = "", second = "", usable = "";
        for (String line : log.split("\n")) {
            if (line.startsWith("RESULT ")) {
                for (String kv : line.substring(7).split(" ")) {
                    int eq = kv.indexOf('=');
                    if (eq > 0) {
                        result.put(kv.substring(0, eq), kv.substring(eq + 1));
                    }
                }
            } else if (line.startsWith("DETAIL ")) {
                detail = line.substring(7);
            } else if (line.startsWith("SECOND ")) {
                second = line.substring(7);
            } else if (line.startsWith("USABLE ")) {
                usable = line.substring(7);
            }
        }
        return new Outcome(process.exitValue(), result, detail, second, usable, log);
    }

    private static void assertRefused(Outcome o, NpuException.Code code, String detailFragment) {
        assertThat(o.exit()).as(o.log()).isZero();
        assertThat(o.result()).as(o.log()).containsEntry("available", "false").containsEntry("code", code.name());
        assertThat(o.detail()).as(o.log()).contains(detailFragment);
        assertThat(o.second()).as("a later use fails the same typed way").isEqualTo(code.name());
        assertThat(o.usable()).as("the JVM stays usable").isEqualTo("true");
    }

    private static String lib(Path p) {
        return NativeBridge.LIBRARY_PROPERTY + "=" + p;
    }

    @Test
    void productionLibraryLoadsWithItsIdentity() throws Exception {
        String digest = NativeBridge.sha256(production);
        Outcome unpinned = probe(lib(production));
        assertThat(unpinned.exit()).as(unpinned.log()).isZero();
        assertThat(unpinned.result()).as(unpinned.log()).containsEntry("available", "true").containsEntry("abi", "2")
                .containsEntry("source", "property").containsEntry("pinned", "false").containsEntry("sha256", digest)
                .containsEntry("path", production.toRealPath().toString()).containsEntry("features", "0x3f");
        assertThat(unpinned.second()).isEqualTo("OK");
        assertThat(unpinned.log()).contains("MISSING LOAD_FAILED");

        Outcome pinned = probe(lib(production), NativeBridge.DIGEST_PROPERTY + "=" + digest);
        assertThat(pinned.result()).as(pinned.log()).containsEntry("available", "true").containsEntry("pinned", "true");
    }

    @Test
    void tamperedLibraryIsRejectedBeforeItIsOpened(@TempDir Path tmp) throws Exception {
        byte[] bytes = Files.readAllBytes(production);
        bytes[bytes.length / 2] ^= 0x5A;
        Path tampered = Files.write(tmp.resolve("libdynamis_npu.dylib"), bytes);
        String original = NativeBridge.sha256(production);
        assertRefused(probe(lib(tampered), NativeBridge.DIGEST_PROPERTY + "=" + original),
                NpuException.Code.LIBRARY_REJECTED, "expects " + original);
    }

    @Test
    void abiMismatchesAreTypedAndNothingElseIsBound() throws Exception {
        assertRefused(probe(lib(tools.resolve("stubs/abi1.dylib"))), NpuException.Code.ABI_MISMATCH,
                "native bridge ABI 1");
        assertRefused(probe(lib(tools.resolve("stubs/abi3.dylib"))), NpuException.Code.ABI_MISMATCH,
                "native bridge ABI 3");
        assertRefused(probe(lib(tools.resolve("stubs/no-features.dylib"))), NpuException.Code.ABI_MISMATCH,
                "lacks required features");
    }

    @Test
    void notABridgeAndMissingLibraryAreUnavailable(@TempDir Path tmp) throws Exception {
        assertRefused(probe(lib(tools.resolve("stubs/not-a-bridge.dylib"))), NpuException.Code.BRIDGE_UNAVAILABLE,
                "is not a DynamisNPU bridge");
        assertRefused(probe(lib(tmp.resolve("absent.dylib"))), NpuException.Code.BRIDGE_UNAVAILABLE,
                "names a missing file");
        Path garbage = Files.writeString(tmp.resolve("garbage.dylib"), "not a Mach-O image");
        assertRefused(probe(lib(garbage)), NpuException.Code.BRIDGE_UNAVAILABLE, "cannot open");
    }

    @Test
    void anImpostorReportingAnotherImageIsRejected() throws Exception {
        assertRefused(probe(lib(tools.resolve("stubs/impostor.dylib"))), NpuException.Code.LIBRARY_REJECTED,
                "but the bridge answering is /usr/lib/libSystem.B.dylib");
    }

    @Test
    void testHookBuildNeedsExplicitApproval() throws Exception {
        Path hooks = tools.resolve("libdynamis_npu_testhooks.dylib");
        assertRefused(probe(lib(hooks)), NpuException.Code.LIBRARY_REJECTED, "is a test-hook build");
        Outcome approved = probe(lib(hooks), NativeBridge.TEST_HOOKS_PROPERTY + "=true");
        assertThat(approved.result()).as(approved.log()).containsEntry("available", "true")
                .containsEntry("features", "0x800000000000003f");
    }

    @Test
    void unsupportedPlatformsAreDistinguishedFromUnavailable() throws Exception {
        assertRefused(probe(lib(production), "os.version=26.4"), NpuException.Code.UNSUPPORTED_PLATFORM,
                "macOS 27 or later");
        assertRefused(probe(lib(production), "os.name=Linux"), NpuException.Code.UNSUPPORTED_PLATFORM,
                "needs macOS");
        assertRefused(probe(lib(production), "os.arch=x86_64"), NpuException.Code.UNSUPPORTED_PLATFORM,
                "aarch64");
    }
}
