import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.dynamisengine.npu.BridgeIdentity;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuRuntime;

/**
 * Lesson 01: discover the runtime. No model is needed.
 *
 * <p>Discovery answers "did the bundled native bridge load, verify and negotiate on this Mac?".
 * It does not qualify an accelerator: a compute unit listed here is one Core AI reports as
 * available, not one any particular model will run on.
 */
public final class HelloNpu {
    public static void main(String[] args) {
        System.out.println("Java " + Runtime.version() + " on " + System.getProperty("os.name") + " "
                + System.getProperty("os.version") + " (" + System.getProperty("os.arch") + ")");

        if (!NpuRuntime.isAvailable()) {
            // Never throws: the reason is a typed NpuException, for example UNSUPPORTED_PLATFORM on
            // an Intel Mac or another OS, or LIBRARY_REJECTED if the embedded library was altered.
            NpuException why = NpuRuntime.unavailableReason().orElseThrow();
            System.out.println("DynamisNPU runtime unavailable: " + why.code() + " (" + why.detail() + ")");
            System.exit(3);
        }

        BridgeIdentity bridge = NpuRuntime.libraryIdentity();
        System.out.println("Runtime available: yes");
        System.out.println("Bridge ABI: " + NpuRuntime.abiVersion());
        System.out.println("Bridge SHA-256: " + bridge.sha256());
        System.out.println("Bridge source: " + bridge.source() + ", digest pinned: " + bridge.digestPinned());
        System.out.println("Bridge features: " + String.join(", ", bridge.featureNames()));

        // runtimeInfoJson() also contains the private path of the extracted library, so print
        // only the fields a reader needs. This simple lookup suits this flat, known document.
        String info = NpuRuntime.runtimeInfoJson();
        System.out.println("macOS: " + text(info, "os_version_string"));
        System.out.println("Core AI device architecture: " + text(info, "device_architecture_name"));
        System.out.println("Compute units Core AI reports: " + list(info, "available_compute_unit_kinds"));
        System.out.println("Enforceable restrictions: " + list(info, "enforceable_restrictions"));
        System.out.println("Discovery is not accelerator qualification: placement is decided by Core AI per model.");

        if (NpuRuntime.abiVersion() != 2 || !bridge.digestPinned()) {
            System.err.println("FAIL: expected ABI 2 with a pinned bridge digest");
            System.exit(1);
        }
    }

    private static String text(String json, String key) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*\"([^\"]*)\"").matcher(json);
        return m.find() ? m.group(1) : "(not reported)";
    }

    private static String list(String json, String key) {
        Matcher m = Pattern.compile("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]").matcher(json);
        return m.find() ? m.group(1).replace("\"", "").replace(",", ", ").replaceAll("\\s+", " ").trim() : "(not reported)";
    }
}
