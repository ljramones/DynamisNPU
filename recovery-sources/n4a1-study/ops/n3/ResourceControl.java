import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import com.sun.management.UnixOperatingSystemMXBean;
import org.dynamisengine.npu.*;

class ResourceControl {
    static long[] sample(Path temp, Path probe) throws Exception {
        long bytes = 0, files = 0;
        try (var paths = Files.walk(temp)) {
            for (var p : (Iterable<Path>)paths::iterator) {
                if (Files.isRegularFile(p, LinkOption.NOFOLLOW_LINKS)) { files++; bytes += Files.size(p); }
            }
        }
        var p = new ProcessBuilder(probe.toString()).start();
        String result = new String(p.getInputStream().readAllBytes()).strip();
        if (p.waitFor() != 0) throw new IllegalStateException("physical footprint query failed");
        var bean = (UnixOperatingSystemMXBean)ManagementFactory.getOperatingSystemMXBean();
        return new long[]{Long.parseLong(result),bean.getOpenFileDescriptorCount(),files,bytes};
    }

    public static void main(String[] args) throws Exception {
        Path fixture = Path.of(args[0]), temp = Path.of(args[1]), probe = Path.of(args[2]);
        var artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        Tensor data = Example.tensor(Files.readAllBytes(fixture.resolve("x.f32")));
        Map<String, Tensor> reference = null;
        long[] base = null;
        System.out.println("cycle,physical_bytes,open_fds,temp_files,temp_bytes,java_copy,bridge_copy");
        for (int cycle = -2; cycle <= 50; cycle++) {
            long copied, bridged;
            try (var m = artifact.prepare(ComputePolicy.CPU_ONLY); var s = m.openSession("main")) {
                var result = s.predict(Map.of("x",data));
                Example.require(result.status() == NpuException.Code.OK, "resource run");
                if (reference == null) reference = result.outputs();
                Example.require(reference.equals(result.outputs()), "resource output drift");
                var totals = s.transferLedger().totals();
                copied = totals.get("javaBytesCopied"); bridged = totals.get("bridgeBytesCopied");
                Example.require(copied == 6208 && bridged == copied, "transfer totals");
            }
            if (cycle == 0 || cycle == 50) { System.gc(); Thread.sleep(1000); }
            long[] v = sample(temp,probe);
            if (cycle == 0) base = v;
            System.out.printf("%d,%d,%d,%d,%d,%d,%d%n",cycle,v[0],v[1],v[2],v[3],copied,bridged);
            Example.require(v[0] < 1024L*1024*1024 && v[3] < 256L*1024*1024 && v[2] < 2048, "absolute resource budget");
            if (base != null) {
                Example.require(v[0]-base[0] < 256L*1024*1024 && v[1]-base[1] <= 32
                    && v[2]-base[2] <= 512 && v[3]-base[3] < 128L*1024*1024, "resource growth budget");
            }
        }
    }
}
