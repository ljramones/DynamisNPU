import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.dynamisengine.npu.ComputePolicy;
import org.dynamisengine.npu.NpuException;
import org.dynamisengine.npu.NpuRuntime;
import org.dynamisengine.npu.Prediction;

/**
 * Lesson 10: rank short passages by meaning with sentence embeddings computed through DynamisNPU.
 *
 * <pre>
 * SemanticSearch &lt;assets-dir&gt; search "&lt;query&gt;" [--corpus file] [--top k] [--policy cpu-only|prefer-neural-engine] [--truncate]
 * SemanticSearch &lt;assets-dir&gt; pair "&lt;text&gt;" "&lt;text&gt;" [--policy ...] [--truncate]
 * </pre>
 *
 * Exit status: 0 done, 1 failure, 2 usage or missing files, 3 runtime unavailable, 4 input refused,
 * 5 assets refused by an integrity check (nothing was loaded).
 */
public final class SemanticSearch {
    private static final Set<String> STOP = Set.of("a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "and", "or", "is", "are",
            "be", "it", "its", "do", "does", "i", "my", "you", "so", "that", "this", "with", "from", "as", "can", "will", "how", "what",
            "when", "which", "much", "there", "any", "has", "have", "if", "out");

    record Passage(String id, String text) {}

    public static void main(String[] args) {
        int status;
        try {
            status = run(args);
        } catch (SentenceEncoder.Refused e) {
            System.err.println("Assets refused: " + e.getMessage());
            status = 5;
        } catch (IOException | IllegalArgumentException e) {
            System.err.println("Error: " + e.getMessage());
            status = 2;
        }
        System.exit(status);
    }

    static int run(String[] args) throws IOException {
        var positional = new ArrayList<String>();
        Path corpusFile = null;
        int top = 5;
        String policyId = "cpu-only";
        boolean truncate = false;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--corpus" -> corpusFile = Path.of(value(args, ++i));
                case "--top" -> top = Integer.parseInt(value(args, ++i));
                case "--policy" -> policyId = value(args, ++i);
                case "--truncate" -> truncate = true;
                default -> positional.add(args[i]);
            }
        }
        boolean search = positional.size() == 3 && positional.get(1).equals("search");
        boolean pair = positional.size() == 4 && positional.get(1).equals("pair");
        if (!search && !pair || top < 1 || !policyId.equals("cpu-only") && !policyId.equals("prefer-neural-engine")) {
            System.err.println("usage: SemanticSearch <assets-dir> search \"<query>\" [--corpus file] [--top k] [--policy cpu-only|prefer-neural-engine] [--truncate]");
            System.err.println("       SemanticSearch <assets-dir> pair \"<text>\" \"<text>\" [--policy cpu-only|prefer-neural-engine] [--truncate]");
            return 2;
        }
        // Integrity checks first: no native code or model is loaded until the assets pass.
        SentenceEncoder.Assets assets = SentenceEncoder.verify(Path.of(positional.get(0)));
        List<Passage> corpus = search ? (corpusFile == null ? readCorpus(bundledCorpus()) : readCorpus(corpusFile)) : List.of();
        if (!NpuRuntime.isAvailable()) {
            var reason = NpuRuntime.unavailableReason().orElseThrow();
            System.err.println("DynamisNPU runtime unavailable: " + reason.code() + " (" + reason.detail() + ")");
            return 3;
        }
        ComputePolicy policy = ComputePolicy.fromId(policyId);
        try (var encoder = new SentenceEncoder(assets, policy, truncate)) {
            header(encoder, policy, truncate);
            if (pair) {
                var a = encoder.embed(positional.get(2));
                var b = encoder.embed(positional.get(3));
                System.out.printf("Text A       \"%s\" (%d tokens%s)%n", positional.get(2), a.tokens(), a.truncated() ? ", truncated" : "");
                System.out.printf("Text B       \"%s\" (%d tokens%s)%n", positional.get(3), b.tokens(), b.truncated() ? ", truncated" : "");
                System.out.printf("Similarity   %.4f%n", SentenceEncoder.cosine(a.vector(), b.vector()));
                System.out.printf("Shared words %d %s%n", shared(positional.get(2), positional.get(3)).size(), shared(positional.get(2), positional.get(3)));
                receipt(b.prediction());
            } else {
                System.out.printf("Corpus       %d passages from %s, each embedded once%n", corpus.size(),
                        corpusFile == null ? "corpus.txt (bundled)" : corpusFile.getFileName());
                var vectors = new LinkedHashMap<String, float[]>();
                for (var p : corpus) vectors.put(p.id(), encoder.embed(p.text()).vector());
                String query = positional.get(2);
                var q = encoder.embed(query);
                System.out.printf("Query        \"%s\" (%d tokens%s)%n%n", query, q.tokens(), q.truncated() ? ", truncated to the limit" : "");
                record Hit(Passage passage, double score, int shared) {}
                var hits = new ArrayList<Hit>();
                for (var p : corpus) hits.add(new Hit(p, SentenceEncoder.cosine(q.vector(), vectors.get(p.id())), shared(query, p.text()).size()));
                hits.sort(Comparator.comparingDouble(Hit::score).reversed().thenComparing(h -> h.passage().id()));
                System.out.println("Rank  Passage  Similarity  Shared words  Text");
                for (int i = 0; i < Math.min(top, hits.size()); i++) {
                    var h = hits.get(i);
                    System.out.printf("%4d  %-7s  %10.4f  %12d  %s%n", i + 1, h.passage().id(), h.score(), h.shared(), clip(h.passage().text(), 72));
                }
                var lexical = new ArrayList<>(hits);
                lexical.sort(Comparator.comparingInt(Hit::shared).reversed().thenComparing(h -> h.passage().id()));
                var words = new ArrayList<String>();
                for (int i = 0; i < Math.min(top, lexical.size()); i++) words.add(lexical.get(i).passage().id() + " (" + lexical.get(i).shared() + ")");
                System.out.println();
                System.out.println("Ranked by shared words instead: " + String.join(", ", words));
                System.out.println("Similarities are cosines of unit vectors (-1 to 1). They rank passages; they are not probabilities.");
                receipt(q.prediction());
            }
            return 0;
        } catch (IllegalArgumentException e) {
            System.err.println("Input refused: " + e.getMessage());
            return 4;
        } catch (NpuException e) {
            System.err.println("DynamisNPU error " + e.code() + ": " + e.detail());
            return 1;
        } catch (ArithmeticException e) {
            System.err.println("Invalid embedding: " + e.getMessage());
            return 1;
        }
    }

    private static void header(SentenceEncoder encoder, ComputePolicy policy, boolean truncate) {
        System.out.println("Model        " + SentenceEncoder.MODEL + ", revision " + SentenceEncoder.REVISION);
        System.out.println("Checked      tokenizer.json (pinned SHA-256) and every package file against " + SentenceEncoder.MANIFEST);
        System.out.println("Tokenizer    BurrToken " + org.dynamisengine.burrtoken.Tokenizer.libraryVersion().orElse("(unversioned)")
                + ", pinned definition " + SentenceEncoder.DEFINITION.substring(0, SentenceEncoder.DEFINITION.indexOf(':') + 9) + "…");
        System.out.println("Package      " + SentenceEncoder.PACKAGE + ", content SHA-256 " + encoder.artifact().sha256());
        System.out.println("Embedding    " + SentenceEncoder.DIMENSION + " dimensions; mean pooling and L2 normalization in Java");
        System.out.println("Limit        " + SentenceEncoder.LENGTH + " tokens per text, including [CLS] and [SEP] (longer text is "
                + (truncate ? "truncated" : "refused; add --truncate to cut it") + ")");
        System.out.println("Policy       requested " + policy.id() + (policy.permitsFallback() ? " (a preference: Core AI may use another unit)" : " (enforced)"));
    }

    private static void receipt(Prediction p) {
        String json = p.receiptJson();
        System.out.println("Receipt      schema " + find(json, "\"schema\"\\s*:\\s*\"([^\"]+)\"") + ", status " + p.status()
                + ", effective policy " + find(json, "\"effective\"\\s*:\\s*\"([^\"]+)\"")
                + ", observed placement " + find(json, "\"observed_placement\"\\s*:\\s*\"([^\"]+)\""));
    }

    static Set<String> shared(String a, String b) {
        var left = words(a);
        left.retainAll(words(b));
        return left;
    }

    private static Set<String> words(String text) {
        var out = new HashSet<String>();
        Matcher m = Pattern.compile("[\\p{L}\\p{N}]+").matcher(text.toLowerCase(Locale.ROOT));
        while (m.find()) if (!STOP.contains(m.group())) out.add(m.group());
        return out;
    }

    static List<Passage> readCorpus(Path file) throws IOException {
        var passages = new ArrayList<Passage>();
        var ids = new HashSet<String>();
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        for (int n = 0; n < lines.size(); n++) {
            String line = lines.get(n);
            if (line.isBlank() || line.startsWith("#")) continue;
            int tab = line.indexOf('\t');
            String id = tab > 0 ? line.substring(0, tab) : String.format("line%03d", n + 1);
            String text = tab > 0 ? line.substring(tab + 1) : line;
            if (!ids.add(id)) throw new IOException(file.getFileName() + " line " + (n + 1) + ": duplicate id " + id);
            if (text.isBlank()) throw new IOException(file.getFileName() + " line " + (n + 1) + ": empty passage");
            passages.add(new Passage(id, text));
        }
        if (passages.isEmpty()) throw new IOException(file.getFileName() + " has no passages");
        return passages;
    }

    private static Path bundledCorpus() throws IOException {
        Path p = Path.of("examples", "10-sentence-embeddings", "corpus.txt");
        if (!Files.isRegularFile(p)) throw new IOException("bundled corpus not found at " + p + "; run from npu-work or pass --corpus");
        return p;
    }

    private static String find(String text, String regex) {
        Matcher m = Pattern.compile(regex).matcher(text);
        return m.find() ? m.group(1) : "unknown";
    }

    private static String clip(String s, int n) {
        return s.length() <= n ? s : s.substring(0, n - 1) + "…";
    }

    private static String value(String[] args, int i) {
        if (i >= args.length) throw new IllegalArgumentException("missing value after " + args[i - 1]);
        return args[i];
    }
}
