import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuRuntime;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.Tensor;

/** F4 on the reviewed 5ff7e02 runtime: close() races an in-flight setInput. Fake ABI 1 library; no model. */
public final class OldF4Demo {
    public static void main(String[] args) throws Throwable {
        SymbolLookup fake = SymbolLookup.libraryLookup(Path.of(System.getProperty("dynamisnpu.native.library")), Arena.global());
        MethodHandle inFlight = Linker.nativeLinker().downcallHandle(fake.find("fake_set_input_in_flight").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT));
        MethodHandle uses = Linker.nativeLinker().downcallHandle(fake.find("fake_uses_after_release").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT));
        Path asset = Files.createTempDirectory("old-f4").resolve("fake.aimodel");
        Files.createDirectory(asset);
        NpuModel model = NpuRuntime.load(asset, ComputePolicy.CPU_ONLY);
        NpuSession session = model.openSession("main");
        Tensor x = Tensor.ofFloat32(new long[] {1, 2, 3}, new float[] {1, 2, 3, 4, 5, 6});
        Thread setter = Thread.ofPlatform().start(() -> session.setInput("x", x));
        while ((int) inFlight.invokeExact() == 0) {
            Thread.onSpinWait();
        }
        String close;
        try {
            session.close();
            close = "returned normally";
        } catch (RuntimeException e) {
            close = "threw " + e.getMessage();
        }
        System.out.println("old runtime: close() while setInput was in flight " + close
                + "; isClosed=" + session.isClosed());
        setter.join();
        int count = (int) uses.invokeExact();
        System.out.println("old runtime: native calls that ran on a released session = " + count);
        System.out.println(count > 0 ? "F4 DEMONSTRATED: an operation reached a released handle" : "F4 not reproduced");
    }
}
