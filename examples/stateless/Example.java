import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.dynamisengine.npu.*;

/** Java 25 external consumer of the staged library and tiny-mlp-v1 package. */
public class Example {
    private static Prediction diagnostic(NpuSession session, Map<String, Tensor> inputs) {
        return session.predict(inputs, Prediction.Profile.DIAGNOSTIC);
    }

    static void require(boolean ok, String detail) {
        if (!ok) throw new IllegalStateException(detail);
    }

    static void record(Path dir, String label, Prediction call, NpuException.Code expected) throws Exception {
        Files.writeString(dir.resolve(label + ".json"), call.receiptJson());
        require(call.status() == expected, label + " returned " + call.status());
        if (expected != NpuException.Code.OK) require(call.outputs().isEmpty(), "stale output");
    }

    static Tensor tensor(byte[] data) {
        return Tensor.of(ScalarType.FLOAT32, new long[]{1,16,64}, data);
    }

    public static void main(String[] args) throws Exception {
        require(NpuRuntime.isAvailable(), "runtime discovery failed " + NpuRuntime.unavailableReason());
        var nativeId = NpuRuntime.libraryIdentity();
        require(nativeId.abi() == 2 && nativeId.digestPinned(), "bridge identity");
        System.out.println("ABI 2 " + nativeId.sha256());
        if (args.length == 1 && args[0].equals("discover")) return;
        if (args.length != 4) throw new IllegalArgumentException("fixture-dir policy output-dir preparation-count");
        Path fixture = Path.of(args[0]), out = Files.createDirectory(Path.of(args[2]));
        ComputePolicy policy = ComputePolicy.fromId(args[1]);
        var artifact = ModelArtifact.inspect(fixture.resolve("tiny-mlp.aimodel"));
        byte[] data = Files.readAllBytes(fixture.resolve("x.f32"));
        Tensor x = tensor(data), zero = tensor(new byte[data.length]);
        int cycles = Integer.parseInt(args[3]);
        require(cycles > 0 && cycles <= 52, "preparation count");
        for (int i = 0; i < cycles; i++) {
            Path dir = Files.createDirectory(out.resolve("prep-" + i));
            Prediction first;
            try (NpuModel m = artifact.prepare(policy)) {
                require(m.functionNames().contains("main"), "function inventory");
                try { m.openSession("absent"); throw new IllegalStateException("unrecognized function accepted"); }
                catch (NpuException e) { require(e.code() == NpuException.Code.NOT_FOUND, "bad function status"); }
                try (NpuSession session = m.openSession("main")) {
                    var sig = session.signature();
                    require(sig.states().isEmpty() && sig.inputs().equals(java.util.List.of(
                            new TensorSpec("x", ScalarType.FLOAT32, java.util.List.of(1L,16L,64L)))), "input descriptor");
                    require(sig.output("y").orElseThrow().equals(new TensorSpec("y",ScalarType.FLOAT32,
                            java.util.List.of(1L,16L,32L))) && sig.output("top").orElseThrow().equals(
                            new TensorSpec("top",ScalarType.INT32,java.util.List.of(1L,16L,1L))), "output descriptor");
                    first = diagnostic(session, Map.of("x",x));
                    record(dir,"first",first,NpuException.Code.OK);
                    try { session.output("absent"); throw new IllegalStateException("unrecognized output accepted"); }
                    catch (NpuException e) { require(e.code() == NpuException.Code.NOT_FOUND, "bad output status"); }
                    record(dir,"missing",diagnostic(session, Map.of()),NpuException.Code.INVALID_ARGUMENT);
                    record(dir,"wrong-type",diagnostic(session, Map.of("x",Tensor.ofInt32(x.shape(),new int[1024]))),
                            NpuException.Code.TYPE_MISMATCH);
                    record(dir,"wrong-shape",diagnostic(session, Map.of("x",Tensor.ofFloat32(new long[]{1},new float[]{1}))),
                            NpuException.Code.SHAPE_MISMATCH);
                    var alternate = diagnostic(session, Map.of("x",zero));
                    record(dir,"alternate",alternate,NpuException.Code.OK);
                    require(!alternate.outputs().get("y").equals(first.outputs().get("y")), "stale result");
                    var repeat = diagnostic(session, Map.of("x",x));
                    record(dir,"repeat",repeat,NpuException.Code.OK);
                    require(repeat.outputs().equals(first.outputs()), "repeat mismatch");
                    Files.writeString(dir.resolve("bridge.json"),session.reportJson());
                }
            }
            for (var e : first.outputs().entrySet()) Files.write(dir.resolve(e.getKey() + ".bin"),e.getValue().bytes());
            Files.writeString(dir.resolve("closed"), "owned outputs read after session and model close\n");
        }
        Files.writeString(out.resolve("process"), Long.toString(ProcessHandle.current().pid()));
    }
}
