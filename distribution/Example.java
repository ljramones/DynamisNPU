import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.dynamisengine.npu.*;
/** External Java 25 example. Supply a compatible Core AI asset and raw little-endian input. */
public class Example {
    public static void main(String[] args) throws Exception {
        var identity = NpuRuntime.libraryIdentity();
        System.out.println("ABI " + identity.abi() + " " + identity.source() + " " + identity.sha256());
        if (args.length == 0) return;
        if (args.length != 6) throw new IllegalArgumentException("asset function inputName dtype shapeCSV rawInput");
        var artifact = ModelArtifact.inspect(Path.of(args[0]));
        long[] shape = java.util.Arrays.stream(args[4].split(",")).mapToLong(Long::parseLong).toArray();
        var x = Tensor.of(ScalarType.valueOf(args[3]), shape, Files.readAllBytes(Path.of(args[5])));
        try (var model = artifact.prepare(ComputePolicy.CPU_ONLY); var session = model.openSession(args[1])) {
            var prediction = session.predict(Map.of(args[2], x));
            if (prediction.status() != NpuException.Code.OK) throw new IllegalStateException(prediction.status().name());
            System.out.print(prediction.receiptJson());
        }
    }
}
