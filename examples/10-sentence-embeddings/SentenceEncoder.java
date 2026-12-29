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
 * <p>Before anything is loaded, {@link #verify} checks the assets: the vocabulary against the publisher's SHA-256 pinned
 * below, and the converted package against the manifest that author.py wrote when it made the package. The model is then
 * prepared and its session opened once; every {@link #embed} call reuses them.
 */
final class SentenceEncoder implements AutoCloseable {
    static final String NAME = "minilm-l6-seq128";
    static final String PACKAGE = NAME + ".aimodel", MANIFEST = NAME + ".manifest";
    static final int LENGTH = 128, DIMENSION = 384;

    // Pinned here, independently of anything generated on your machine.
    static final String MODEL = "sentence-transformers/all-MiniLM-L6-v2";
    static final String REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";
    static final String VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3";
    static final String CONTRACT = "main input_ids:int32:1x" + LENGTH + " attention_mask:int32:1x" + LENGTH
            + " -> last_hidden_state:float32:1x" + LENGTH + "x" + DIMENSION;

    private static final Pattern FILE_LINE = Pattern.compile("file ([0-9a-f]{64}) (0|[1-9][0-9]{0,11}) (\\S+)");
    private static final Pattern SEGMENT = Pattern.compile("[A-Za-z0-9._-]+");

    private final WordPieceTokenizer tokenizer;
    private final ModelArtifact artifact;
    private final NpuModel model;
    private final NpuSession session;
    private final boolean truncate;

    /** One embedding and what produced it. */
    record Embedding(float[] vector, int tokens, int pieces, boolean truncated, Prediction prediction) {}

    /** Assets that passed {@link #verify}: the vocabulary bytes that were hashed, and the checked package. */
    record Assets(byte[] vocab, Path modelPackage) {}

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
        this.tokenizer = WordPieceTokenizer.load(assets.vocab());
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
     * Checks the assets folder without loading native code or the model. vocab.txt must have the pinned SHA-256; its bytes
     * are returned so the tokenizer parses exactly what was hashed. The manifest must name this model, revision, contract
     * and vocabulary, and list every file of the package with its size and SHA-256: the package must contain exactly
     * those regular files, unchanged, and nothing else (no symbolic links).
     *
     * <p>The manifest is generated on your machine, so it detects a damaged, incomplete, stale or mixed-up package. It
     * cannot prove authenticity: someone who replaces both the package and its manifest is not detected here (the
     * contract check after loading still refuses a package with the wrong inputs or outputs).
     *
     * @throws IOException if a required file is missing; {@link Refused} if a check fails
     */
    static Assets verify(Path dir) throws IOException {
        Path vocab = dir.resolve("vocab.txt"), manifest = dir.resolve(MANIFEST), modelPackage = dir.resolve(PACKAGE);
        if (!Files.exists(vocab, LinkOption.NOFOLLOW_LINKS) || !Files.exists(modelPackage, LinkOption.NOFOLLOW_LINKS)) {
            throw new IOException("expected vocab.txt and " + PACKAGE + " in " + dir + " (see the README, \"Prepare the model\")");
        }
        if (!Files.exists(manifest, LinkOption.NOFOLLOW_LINKS)) {
            throw new Refused(MANIFEST + " is missing from " + dir + "; prepare the model again with author.py");
        }
        if (!Files.isRegularFile(vocab, LinkOption.NOFOLLOW_LINKS)) throw new Refused("vocab.txt is not a regular file");
        if (!Files.isRegularFile(manifest, LinkOption.NOFOLLOW_LINKS)) throw new Refused(MANIFEST + " is not a regular file");
        if (!Files.isDirectory(modelPackage, LinkOption.NOFOLLOW_LINKS)) throw new Refused(PACKAGE + " is not a directory");

        byte[] vocabBytes = Files.readAllBytes(vocab);
        String vocabSha = HexFormat.of().formatHex(sha256().digest(vocabBytes));
        if (!vocabSha.equals(VOCAB_SHA256)) {
            throw new Refused("vocab.txt has SHA-256 " + vocabSha + ", not the publisher's " + VOCAB_SHA256 + " (revision " + REVISION + ")");
        }
        verifyPackage(manifest, modelPackage);
        return new Assets(vocabBytes, modelPackage);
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
