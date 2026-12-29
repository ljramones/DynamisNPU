import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.dynamisengine.burrtoken.ModelInput;
import org.dynamisengine.burrtoken.ModelInputOptions;
import org.dynamisengine.burrtoken.ModelInputs;
import org.dynamisengine.burrtoken.Tokenizer;
import org.dynamisengine.burrtoken.TokenizerFailure;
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
 * Text to a unit-length 384-dimensional sentence embedding: the publisher's tokenizer through BurrToken 2.2.0, the
 * MiniLM encoder through DynamisNPU, then mean pooling over real tokens and L2 normalization, each applied once, here in
 * Java.
 *
 * <p>Before any native code or the model is loaded, {@link #verify} checks the assets: the publisher's tokenizer.json
 * against the SHA-256 pinned below, and the converted package against the manifest that author.py wrote when it made the
 * package. BurrToken then loads tokenizer.json only if it has the trusted definition identity pinned below, and confirms
 * it read the pinned bytes. The model is then prepared and its session opened once; every {@link #embed} call reuses
 * them.
 */
final class SentenceEncoder implements AutoCloseable {
    static final String NAME = "minilm-l6-seq128";
    static final String PACKAGE = NAME + ".aimodel", MANIFEST = NAME + ".manifest";
    static final int LENGTH = 128, DIMENSION = 384;

    // Pinned here, independently of anything generated on your machine.
    static final String MODEL = "sentence-transformers/all-MiniLM-L6-v2";
    static final String REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";
    static final String TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037";
    /** BurrToken's identity for the tokenizer that file defines (normalization, splitting, vocabulary, special tokens). */
    static final String DEFINITION = "burr.hf-wordpiece.v3:c8b5ea7807f47995c06844b8d9cf0137b59e0afbf8216bc986eb714f204a8f45";
    /** The vocabulary the package's embedding table was built for; author.py writes it into the manifest. */
    static final String VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3";
    static final String CONTRACT = "main input_ids:int32:1x" + LENGTH + " attention_mask:int32:1x" + LENGTH
            + " -> last_hidden_state:float32:1x" + LENGTH + "x" + DIMENSION;

    private static final Pattern FILE_LINE = Pattern.compile("file ([0-9a-f]{64}) (0|[1-9][0-9]{0,11}) (\\S+)");
    private static final Pattern SEGMENT = Pattern.compile("[A-Za-z0-9._-]+");

    private static final ModelInputOptions REFUSE = ModelInputOptions.refusing(LENGTH).withParseSpecial(true);
    private static final ModelInputOptions TRUNCATE = ModelInputOptions.truncating(LENGTH).withParseSpecial(true);

    private final ModelInputs inputs;
    private final ModelArtifact artifact;
    private final NpuModel model;
    private final NpuSession session;
    private final boolean truncate;

    /** One embedding and what produced it. */
    record Embedding(float[] vector, int tokens, boolean truncated, Prediction prediction) {}

    /** The model's two input tensors for one text, exactly as {@link #embed} passes them to Tensor.ofInt32. */
    record Inputs(int[] ids, int[] mask, int tokens, boolean truncated) {}

    /** Assets that passed {@link #verify}: the tokenizer loaded from the checked tokenizer.json, and the checked package. */
    record Assets(Tokenizer tokenizer, Path modelPackage) {}

    /** The assets are present but fail an integrity check. Nothing has been loaded. */
    static final class Refused extends IOException {
        private static final long serialVersionUID = 1L;

        Refused(String message) {
            super(message);
        }
    }

    SentenceEncoder(Path assets, ComputePolicy policy, boolean truncate) throws IOException {
        this(verify(assets), policy, truncate);
    }

    SentenceEncoder(Assets assets, ComputePolicy policy, boolean truncate) throws IOException {
        this.inputs = assets.tokenizer().modelInputs();
        this.truncate = truncate;
        this.artifact = ModelArtifact.inspect(assets.modelPackage());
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

    /**
     * Checks the assets folder and loads the tokenizer, without loading native code or the model. tokenizer.json must
     * have the pinned SHA-256, and BurrToken must accept it as the pinned definition ({@link #loadTokenizer}). The
     * manifest must name this model, revision, contract and vocabulary, and list every file of the package with its size
     * and SHA-256: the package must contain exactly those regular files, unchanged, and nothing else (no symbolic links).
     *
     * <p>The manifest is generated on your machine, so it detects a damaged, incomplete, stale or mixed-up package. It
     * cannot prove authenticity: someone who replaces both the package and its manifest is not detected here (the
     * contract check after loading still refuses a package with the wrong inputs or outputs).
     *
     * @throws IOException if a required file is missing; {@link Refused} if a check fails
     */
    static Assets verify(Path dir) throws IOException {
        Path tokenizer = dir.resolve("tokenizer.json"), manifest = dir.resolve(MANIFEST), modelPackage = dir.resolve(PACKAGE);
        if (!Files.exists(tokenizer, LinkOption.NOFOLLOW_LINKS) || !Files.exists(modelPackage, LinkOption.NOFOLLOW_LINKS)) {
            throw new IOException("expected tokenizer.json and " + PACKAGE + " in " + dir + " (see the README, \"Prepare the model\")");
        }
        if (!Files.exists(manifest, LinkOption.NOFOLLOW_LINKS)) {
            throw new Refused(MANIFEST + " is missing from " + dir + "; prepare the model again with author.py");
        }
        if (!Files.isRegularFile(tokenizer, LinkOption.NOFOLLOW_LINKS)) throw new Refused("tokenizer.json is not a regular file");
        if (!Files.isRegularFile(manifest, LinkOption.NOFOLLOW_LINKS)) throw new Refused(MANIFEST + " is not a regular file");
        if (!Files.isDirectory(modelPackage, LinkOption.NOFOLLOW_LINKS)) throw new Refused(PACKAGE + " is not a directory");

        String tokenizerSha = sha256(tokenizer);
        if (!tokenizerSha.equals(TOKENIZER_SHA256)) {
            throw new Refused("tokenizer.json has SHA-256 " + tokenizerSha + ", not the publisher's " + TOKENIZER_SHA256 + " (revision " + REVISION + ")");
        }
        verifyPackage(manifest, modelPackage);
        return new Assets(loadTokenizer(tokenizer), modelPackage);
    }

    /**
     * Loads a checked tokenizer.json with BurrToken's experimental Hugging Face WordPiece support. BurrToken refuses the
     * file unless its definition has the identity pinned in {@link #DEFINITION}; the bytes it actually read must also have
     * the pinned SHA-256 (the file cannot have changed since {@link #verify}). Declared truncation and padding in the file
     * are recorded by BurrToken but never applied: this class chooses the frame.
     *
     * @throws Refused if BurrToken refuses the definition or read other bytes
     */
    private static Tokenizer loadTokenizer(Path file) throws IOException {
        Tokenizer tokenizer;
        try {
            tokenizer = Tokenizer.loadExperimental(file, DEFINITION);
        } catch (IllegalArgumentException e) {
            String code = e instanceof TokenizerFailure f ? f.code() + ": " : "";
            throw new Refused("tokenizer.json is not the pinned tokenizer definition (" + code + e.getMessage() + ")");
        }
        String read = tokenizer.provenance().map(Tokenizer.Provenance::fileSha256).orElse("none");
        if (!read.equals(TOKENIZER_SHA256)) throw new Refused("tokenizer.json changed while it was loaded (SHA-256 " + read + ")");
        return tokenizer;
    }

    private static void verifyPackage(Path manifestFile, Path modelPackage) throws IOException {
        String text;
        try {
            text = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(Files.readAllBytes(manifestFile))).toString();
        } catch (CharacterCodingException e) {
            throw new Refused(MANIFEST + " is not valid UTF-8");
        }
        if (!text.endsWith("\n") || text.indexOf('\r') >= 0) throw new Refused(MANIFEST + " must be lines that each end in a line feed");
        String[] lines = text.substring(0, text.length() - 1).split("\n", -1);
        String[] header = {"dynamisnpu-example-package 1", "name " + NAME, "model " + MODEL, "revision " + REVISION,
                "contract " + CONTRACT, "vocab " + VOCAB_SHA256};
        for (int i = 0; i < header.length; i++) {
            if (i >= lines.length || !lines[i].equals(header[i])) {
                throw new Refused(MANIFEST + " line " + (i + 1) + " is \"" + (i < lines.length ? clip(lines[i]) : "") + "\", expected \"" + header[i] + "\"");
            }
        }
        var listed = new TreeMap<String, Matcher>();
        String previous = "";
        int last = lines.length - 1;
        for (int i = header.length; i < last; i++) {
            Matcher m = FILE_LINE.matcher(lines[i]);
            if (!m.matches()) throw new Refused(MANIFEST + " line " + (i + 1) + " is not a file entry: \"" + clip(lines[i]) + "\"");
            String path = m.group(3);
            if (!safe(path)) throw new Refused(MANIFEST + " line " + (i + 1) + " has an unsafe path: " + clip(path));
            if (path.compareTo(previous) <= 0) throw new Refused(MANIFEST + " line " + (i + 1) + ": " + path + " is repeated or out of order");
            previous = path;
            listed.put(path, m);
        }
        if (listed.isEmpty() || last < header.length || !lines[last].equals("files " + listed.size())) {
            throw new Refused(MANIFEST + " must list at least one file and end with \"files " + listed.size() + "\"");
        }

        var found = new TreeMap<String, Path>();
        Files.walkFileTree(modelPackage, new SimpleFileVisitor<>() {
            @Override
            public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) throws IOException {
                String rel = relative(modelPackage, file);
                if (attrs.isSymbolicLink()) throw new Refused(PACKAGE + "/" + rel + " is a symbolic link");
                if (!attrs.isRegularFile()) throw new Refused(PACKAGE + "/" + rel + " is not a regular file");
                found.put(rel, file);
                return FileVisitResult.CONTINUE;
            }
        });
        for (String path : listed.keySet()) if (!found.containsKey(path)) throw new Refused(PACKAGE + "/" + path + " is missing");
        for (String path : found.keySet()) if (!listed.containsKey(path)) throw new Refused(PACKAGE + "/" + path + " is not in the manifest");
        for (var e : listed.entrySet()) {
            Path file = found.get(e.getKey());
            long size = Files.size(file);
            if (size != Long.parseLong(e.getValue().group(2))) {
                throw new Refused(PACKAGE + "/" + e.getKey() + " has " + size + " bytes, the manifest says " + e.getValue().group(2));
            }
            if (!sha256(file).equals(e.getValue().group(1))) throw new Refused(PACKAGE + "/" + e.getKey() + " differs from its manifest SHA-256");
        }
    }

    /** A relative path of plain names: letters, digits, '.', '_' and '-', separated by '/', never "." or "..". */
    private static boolean safe(String path) {
        for (String segment : path.split("/", -1)) {
            if (!SEGMENT.matcher(segment).matches() || segment.equals(".") || segment.equals("..")) return false;
        }
        return true;
    }

    private static String relative(Path root, Path file) {
        var names = new StringBuilder();
        for (Path name : root.relativize(file)) names.append(names.isEmpty() ? "" : "/").append(name);
        return names.toString();
    }

    private static String sha256(Path file) throws IOException {
        MessageDigest digest = sha256();
        try (InputStream in = Files.newInputStream(file, LinkOption.NOFOLLOW_LINKS)) {
            byte[] buffer = new byte[1 << 20];
            for (int n; (n = in.read(buffer)) > 0; ) digest.update(buffer, 0, n);
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    private static String clip(String s) {
        return s.length() <= 100 ? s : s.substring(0, 99) + "…";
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

    /** This encoder's input tensors for one text; see {@link #inputs(ModelInputs, String, boolean)}. */
    Inputs inputs(String text) {
        return inputs(inputs, text, truncate);
    }

    /**
     * One text as the model's input tensors: [CLS] pieces [SEP], then padding with ID 0 and mask 0 to {@value #LENGTH},
     * as BurrToken frames it for this tokenizer. Literal special tokens in the text, such as [SEP], are read as those
     * tokens, as in the publisher's tokenizer. Text with more than {@value #LENGTH} - 2 pieces is refused, or with
     * {@code truncate} cut to its first {@value #LENGTH} - 2 pieces. Text with no pieces is refused. Token type IDs must
     * be 0: author.py builds token type 0 into the package.
     *
     * @throws IllegalArgumentException for text with no pieces, too many pieces without truncation, or malformed UTF-16
     */
    static Inputs inputs(ModelInputs inputs, String text, boolean truncate) {
        ModelInput in;
        try {
            in = inputs.single(text, truncate ? TRUNCATE : REFUSE);
        } catch (IllegalArgumentException e) {
            if (e instanceof TokenizerFailure f && f.code() == TokenizerFailure.Code.LIMIT_EXCEEDED) {
                throw new IllegalArgumentException("more than the example limit of " + LENGTH + " tokens (" + e.getMessage()
                        + "); use --truncate to keep the first " + LENGTH, e);
            }
            throw e;
        }
        if (in.length() == 2) throw new IllegalArgumentException("text has no tokens (empty or only whitespace and control characters)");
        int[] types = in.tokenTypeIds();
        for (int t : types) if (t != 0) throw new IllegalStateException("token type " + t + "; the package supports type 0 only");
        if (in.width() != LENGTH) throw new IllegalStateException("model input width " + in.width() + ", expected " + LENGTH);
        return new Inputs(in.inputIds(), in.attentionMask(), in.length(), in.truncated());
    }

    /**
     * Embeds one text. Throws IllegalArgumentException for text with no tokens, malformed UTF-16 or, without truncation,
     * more than {@value #LENGTH} tokens; NpuException if the prediction fails; ArithmeticException for non-finite or zero
     * output.
     */
    Embedding embed(String text) {
        Inputs in = inputs(inputs, text, truncate);
        long[] shape = {1, LENGTH};
        Prediction p = session.predict(Map.of("input_ids", Tensor.ofInt32(shape, in.ids()),
                "attention_mask", Tensor.ofInt32(shape, in.mask())));
        if (p.status() != NpuException.Code.OK) throw new NpuException(p.status(), "prediction failed");
        float[] hidden = p.outputs().get("last_hidden_state").toFloatArray();
        if (hidden.length != LENGTH * DIMENSION) throw new ArithmeticException("unexpected output size " + hidden.length);
        return new Embedding(poolAndNormalize(hidden, in.mask()), in.tokens(), in.truncated(), p);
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
