import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.FunctionSignature;
import org.dynamisengine.npu.ModelArtifact;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuModel;
import org.dynamisengine.npu.NpuSession;
import org.dynamisengine.npu.Prediction;
import org.dynamisengine.npu.ScalarType;
import org.dynamisengine.npu.Tensor;
import org.dynamisengine.npu.TensorSpec;

/**
 * Text to a unit-length 384-dimensional sentence embedding: WordPiece tokens, the MiniLM encoder through DynamisNPU,
 * then mean pooling over real tokens and L2 normalization, each applied once, here in Java.
 *
 * <p>The model is prepared and its session opened once; every {@link #embed} call reuses them.
 */
final class SentenceEncoder implements AutoCloseable {
    static final String PACKAGE = "minilm-l6-seq128.aimodel";
    static final int LENGTH = 128, DIMENSION = 384;

    private final WordPieceTokenizer tokenizer;
    private final ModelArtifact artifact;
    private final NpuModel model;
    private final NpuSession session;
    private final boolean truncate;

    /** One embedding and what produced it. */
    record Embedding(float[] vector, int tokens, int pieces, boolean truncated, Prediction prediction) {}

    SentenceEncoder(Path assets, ComputePolicy policy, boolean truncate) throws IOException {
        Path vocab = assets.resolve("vocab.txt"), modelPackage = assets.resolve(PACKAGE);
        if (!Files.isRegularFile(vocab) || !Files.isDirectory(modelPackage)) {
            throw new IOException("expected vocab.txt and " + PACKAGE + " in " + assets + " (see the README, \"Prepare the model\")");
        }
        this.tokenizer = WordPieceTokenizer.load(vocab);
        this.truncate = truncate;
        this.artifact = ModelArtifact.inspect(modelPackage);
        NpuModel prepared = artifact.prepare(policy);
        try {
            requireContract(prepared.signature("main"));
            this.session = prepared.openSession("main");
        } catch (RuntimeException e) {
            prepared.close();
            throw e;
        }
        this.model = prepared;
    }

    /** Refuses a package that is not the encoder this example expects (wrong asset, wrong export). */
    private static void requireContract(FunctionSignature f) {
        var expected = List.of(new TensorSpec("input_ids", ScalarType.INT32, List.of(1L, (long) LENGTH)),
                new TensorSpec("attention_mask", ScalarType.INT32, List.of(1L, (long) LENGTH)));
        var output = new TensorSpec("last_hidden_state", ScalarType.FLOAT32, List.of(1L, (long) LENGTH, (long) DIMENSION));
        if (!f.inputs().equals(expected) || !f.outputs().equals(List.of(output)) || !f.states().isEmpty()) {
            throw new NpuException(NpuException.Code.LOAD_FAILED, "package does not declare the MiniLM encoder contract: " + f);
        }
    }

    ModelArtifact artifact() {
        return artifact;
    }

    NpuModel model() {
        return model;
    }

    WordPieceTokenizer tokenizer() {
        return tokenizer;
    }

    /**
     * Embeds one text. Throws IllegalArgumentException for text with no tokens or, without truncation, more than
     * {@value #LENGTH} tokens; NpuException if the prediction fails; ArithmeticException for non-finite or zero output.
     */
    Embedding embed(String text) {
        var enc = tokenizer.encode(text, LENGTH, truncate);
        if (enc == null) throw new IllegalArgumentException("text has no tokens (empty or only whitespace and control characters)");
        long[] shape = {1, LENGTH};
        Prediction p = session.predict(Map.of("input_ids", Tensor.ofInt32(shape, enc.ids()),
                "attention_mask", Tensor.ofInt32(shape, enc.mask())));
        if (p.status() != NpuException.Code.OK) throw new NpuException(p.status(), "prediction failed");
        float[] hidden = p.outputs().get("last_hidden_state").toFloatArray();
        if (hidden.length != LENGTH * DIMENSION) throw new ArithmeticException("unexpected output size " + hidden.length);
        return new Embedding(poolAndNormalize(hidden, enc.mask()), enc.tokens(), enc.pieces(), enc.truncated(), p);
    }

    /** Mean of the token vectors where mask is 1 (padding excluded), then division by the L2 norm. */
    static float[] poolAndNormalize(float[] hidden, int[] mask) {
        double[] sum = new double[DIMENSION];
        int count = 0;
        for (int t = 0; t < LENGTH; t++) {
            for (int d = 0; d < DIMENSION; d++) {
                float v = hidden[t * DIMENSION + d];
                if (!Float.isFinite(v)) throw new ArithmeticException("non-finite model output at token " + t + ", dimension " + d);
                if (mask[t] == 1) sum[d] += v;
            }
            count += mask[t];
        }
        double norm = 0;
        for (int d = 0; d < DIMENSION; d++) {
            sum[d] /= count;
            norm += sum[d] * sum[d];
        }
        norm = Math.sqrt(norm);
        if (!(norm > 1e-12)) throw new ArithmeticException("zero-length embedding; it has no direction to compare");
        float[] unit = new float[DIMENSION];
        for (int d = 0; d < DIMENSION; d++) unit[d] = (float) (sum[d] / norm);
        return unit;
    }

    /** Cosine similarity of two unit vectors: their dot product, from -1 to 1. */
    static double cosine(float[] a, float[] b) {
        double dot = 0;
        for (int i = 0; i < a.length; i++) dot += (double) a[i] * b[i];
        return dot;
    }

    @Override
    public void close() {
        session.close();
        model.close();
    }
}
