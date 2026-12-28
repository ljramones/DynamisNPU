import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.HexFormat;
import java.util.Map;
import org.dynamisengine.npu.*;

/** Standalone Java 25 client for the frozen R2B-6 process protocol. */
public final class PlacementConsumer {
    private static void marker(Path out, String phase) throws Exception {
        long before = System.nanoTime();
        Instant wall = Instant.now();
        long after = System.nanoTime();
        Files.writeString(out.resolve("markers.csv"), phase + "," + before + "," + wall + "," + after + "\n",
                          StandardOpenOption.CREATE, StandardOpenOption.APPEND);
    }

    public static void main(String[] args) throws Exception {
        Path fixture = Path.of(args[0]);
        Path out = Files.createDirectory(Path.of(args[2]));
        marker(out, "entry");
        var artifact = ModelArtifact.inspect(fixture.resolve("r2b6-ffn-swiglu-fp16.aimodel"));
        var input = Tensor.of(ScalarType.FLOAT16,new long[]{1,128,512}, Files.readAllBytes(fixture.resolve("x.f16")));
        var request = Map.of("x", input);
        Files.writeString(out.resolve("process"), ProcessHandle.current().pid() + "\n");
        int count = 0;
        for (var refused : new ComputePolicy[]{ComputePolicy.EXCLUDE_GPU,ComputePolicy.REQUIRE_NEURAL_ENGINE}) {
            try (var unexpected = artifact.prepare(refused)) {
                throw new IllegalStateException("admitted " + refused);
            } catch (NpuException e) {
                if (e.code() != NpuException.Code.POLICY_REFUSED) throw e;
                Files.writeString(out.resolve("admission.csv"), refused.id()+",prepare,POLICY_REFUSED,"+count+"\n",
                                  StandardOpenOption.CREATE,StandardOpenOption.APPEND);
            }
        }
        marker(out,"prepare");
        try (var model = args[1].equals("explicit-alternative")
                        ? artifact.prepareCpuOnlyAlternative(ComputePolicy.EXCLUDE_GPU)
                        : artifact.prepare(ComputePolicy.fromId(args[1]))) {
            marker(out,"admit");
            try (var session = model.openSession("main")) {
                marker(out,"ready");
                int[] sizes = args[1].equals("explicit-alternative") || args[1].equals("default")
                        ? new int[]{1} : new int[]{1,64,16,4,1};
                for (int segment=0;segment<sizes.length;segment++) {
                    if (segment > 0) Thread.sleep(segment==1 ? 750 : 500);
                    for (int j=0;j<sizes[segment];j++) {
                        var prediction=session.predict(request);
                        if (prediction.status()!=NpuException.Code.OK ||
                            !prediction.evidenceOutcome(Prediction.EvidenceRequirement.ATTRIBUTABLE_NEURAL_ENGINE).equals("unmet"))
                            throw new IllegalStateException("prediction/evidence outcome " + prediction.status());
                        var tensor=prediction.outputs().get("y");
                        if (tensor.type()!=ScalarType.FLOAT16 || !tensor.shapeList().equals(java.util.List.of(1L,128L,512L)))
                            throw new IllegalStateException("unexpected output descriptor");
                        byte[] y=tensor.bytes();
                        String digest=HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(y));
                        Path distinct=out.resolve(digest+".bin");
                        if (!Files.exists(distinct)) Files.write(distinct,y,StandardOpenOption.CREATE_NEW);
                        Files.writeString(out.resolve("call-"+count+".json"),prediction.receiptJson(),StandardOpenOption.CREATE_NEW);
                        Files.writeString(out.resolve("calls.csv"),count+","+segment+","+j+","+prediction.receiptSha256()+","+digest+"\n",
                                          StandardOpenOption.CREATE,StandardOpenOption.APPEND);
                        count++;
                    }
                }
                marker(out,"teardown");
            }
        }
        marker(out,"closed");
    }
}
