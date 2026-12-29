import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * The uncased BERT WordPiece tokenizer of sentence-transformers/all-MiniLM-L6-v2, written for this example only.
 *
 * <p>It reproduces the publisher's tokenizer.json pipeline: BertNormalizer (clean text, pad CJK ideographs, strip
 * accents, lowercase), BertPreTokenizer (split on whitespace and punctuation) and WordPiece (greedy longest match,
 * "##" continuations, [UNK] for words over 100 characters or with no match). The publisher's [CLS] and [SEP] template
 * is applied by {@link #encode}. IDs come from the publisher's vocab.txt: line n is token n.
 *
 * <p>Character classes come from Java's Unicode tables. The publisher's tokenizer uses older ones, so a character
 * assigned or reclassified in recent Unicode versions can split differently. Example: U+2E52 has been punctuation since
 * Unicode 13. In "ab\u2E52cd" the publisher sees one word it cannot match and gives the single token [UNK] (100); this
 * tokenizer splits at the punctuation and gives "ab", [UNK], "cd" (11113, 100, 3729). This was the only difference
 * from the publisher's tokenizer in the 3,209 inputs tested.
 */
final class WordPieceTokenizer {
    static final int PAD = 0, UNK = 100, CLS = 101, SEP = 102;
    private static final int MAX_WORD_CHARS = 100;
    private static final Pattern SPECIAL = Pattern.compile("\\[(?:PAD|UNK|CLS|SEP|MASK)\\]");

    private final Map<String, Integer> vocab;

    private WordPieceTokenizer(Map<String, Integer> vocab) {
        this.vocab = vocab;
    }

    /**
     * Builds the tokenizer from the bytes of vocab.txt. The caller passes the same bytes whose SHA-256 it has already
     * checked (see {@link SentenceEncoder#verify}), so what is parsed is exactly what was verified. The structural checks
     * below remain as a second line of defence.
     */
    static WordPieceTokenizer load(byte[] vocabTxt) throws IOException {
        String text;
        try {
            text = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(vocabTxt)).toString();
        } catch (CharacterCodingException e) {
            throw new IOException("vocab.txt is not valid UTF-8");
        }
        List<String> lines = text.lines().toList();
        var vocab = new HashMap<String, Integer>(lines.size() * 2);
        for (int id = 0; id < lines.size(); id++) {
            if (vocab.putIfAbsent(lines.get(id), id) != null) throw new IOException("duplicate vocabulary entry at line " + (id + 1));
        }
        if (vocab.size() != 30522 || !Integer.valueOf(UNK).equals(vocab.get("[UNK]")) || !Integer.valueOf(CLS).equals(vocab.get("[CLS]"))
                || !Integer.valueOf(SEP).equals(vocab.get("[SEP]")) || !Integer.valueOf(PAD).equals(vocab.get("[PAD]"))) {
            throw new IOException("vocab.txt is not the all-MiniLM-L6-v2 vocabulary");
        }
        return new WordPieceTokenizer(vocab);
    }

    /** One text as model input: [CLS] pieces [SEP], then padding to {@code length}. */
    record Encoding(int[] ids, int[] mask, int tokens, int pieces, boolean truncated) {}

    /**
     * Tokenizes {@code text} for a fixed sequence {@code length} (special tokens included). Returns null if the text
     * has no pieces. If it has more than {@code length - 2} pieces it is refused, or with {@code truncate} cut to the
     * first {@code length - 2}, as the publisher's tokenizer does.
     */
    Encoding encode(String text, int length, boolean truncate) {
        int[] pieces = pieces(text);
        if (pieces.length == 0) return null;
        int room = length - 2;
        if (pieces.length > room && !truncate) {
            throw new IllegalArgumentException(pieces.length + 2 + " tokens, more than the example limit of " + length
                    + " (use --truncate to keep the first " + length + ")");
        }
        int kept = Math.min(pieces.length, room);
        int[] ids = new int[length], mask = new int[length];
        ids[0] = CLS;
        System.arraycopy(pieces, 0, ids, 1, kept);
        ids[kept + 1] = SEP;
        for (int i = 0; i < kept + 2; i++) mask[i] = 1;
        return new Encoding(ids, mask, kept + 2, pieces.length, kept < pieces.length);
    }

    /**
     * WordPiece IDs of {@code text}, without the added [CLS] and [SEP]. As in the publisher's tokenizer, the exact
     * spellings [PAD], [UNK], [CLS], [SEP] and [MASK] inside the text are read as those special tokens.
     */
    int[] pieces(String text) {
        var out = new ArrayList<Integer>();
        Matcher m = SPECIAL.matcher(text);
        int from = 0;
        while (m.find()) {
            for (String word : words(normalize(text.substring(from, m.start())))) wordPiece(word, out);
            out.add(vocab.get(m.group()));
            from = m.end();
        }
        for (String word : words(normalize(text.substring(from)))) wordPiece(word, out);
        return out.stream().mapToInt(Integer::intValue).toArray();
    }

    static String normalize(String text) {
        var cleaned = new StringBuilder(text.length());
        text.codePoints().forEach(c -> {
            if (c == 0 || c == 0xFFFD || isControl(c)) return;
            if (isWhitespace(c)) cleaned.append(' ');
            else if (isCjk(c)) cleaned.append(' ').appendCodePoint(c).append(' ');
            else cleaned.appendCodePoint(c);
        });
        var lowered = new StringBuilder(cleaned.length());
        Normalizer.normalize(cleaned, Normalizer.Form.NFD).codePoints()
                .filter(c -> Character.getType(c) != Character.NON_SPACING_MARK)
                .forEach(c -> lowered.append(new String(Character.toChars(c)).toLowerCase(Locale.ROOT)));
        return lowered.toString();
    }

    static List<String> words(String normalized) {
        var words = new ArrayList<String>();
        var word = new StringBuilder();
        normalized.codePoints().forEach(c -> {
            if (isWhitespace(c) || isPunctuation(c)) {
                if (!word.isEmpty()) words.add(word.toString());
                word.setLength(0);
                if (isPunctuation(c)) words.add(new String(Character.toChars(c)));
            } else {
                word.appendCodePoint(c);
            }
        });
        if (!word.isEmpty()) words.add(word.toString());
        return words;
    }

    private void wordPiece(String word, List<Integer> out) {
        int[] cps = word.codePoints().toArray();
        if (cps.length > MAX_WORD_CHARS) {
            out.add(UNK);
            return;
        }
        var pieces = new ArrayList<Integer>();
        int start = 0;
        while (start < cps.length) {
            Integer match = null;
            int end = cps.length;
            for (; end > start; end--) {
                String piece = (start > 0 ? "##" : "") + new String(cps, start, end - start);
                match = vocab.get(piece);
                if (match != null) break;
            }
            if (match == null) {
                out.add(UNK);
                return;
            }
            pieces.add(match);
            start = end;
        }
        out.addAll(pieces);
    }

    /** Unicode White_Space, with tab, line feed and carriage return. */
    static boolean isWhitespace(int c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x85 || c == 0xA0 || c == 0x1680
                || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }

    /**
     * Control (Cc), format (Cf), private-use (Co) and surrogate (Cs) characters, except tab, line feed and carriage
     * return. Unassigned code points are kept, as the publisher's tokenizer keeps them (they become [UNK]).
     */
    static boolean isControl(int c) {
        if (c == '\t' || c == '\n' || c == '\r') return false;
        int t = Character.getType(c);
        return t == Character.CONTROL || t == Character.FORMAT || t == Character.PRIVATE_USE || t == Character.SURROGATE;
    }

    /** ASCII punctuation, or any Unicode punctuation category (Pc, Pd, Ps, Pe, Pi, Pf, Po). */
    static boolean isPunctuation(int c) {
        if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) return true;
        int t = Character.getType(c);
        return t == Character.CONNECTOR_PUNCTUATION || t == Character.DASH_PUNCTUATION || t == Character.START_PUNCTUATION
                || t == Character.END_PUNCTUATION || t == Character.INITIAL_QUOTE_PUNCTUATION
                || t == Character.FINAL_QUOTE_PUNCTUATION || t == Character.OTHER_PUNCTUATION;
    }

    /** The CJK ideograph ranges the publisher's tokenizer pads with spaces (note: from U+2B920, not U+2B820). */
    static boolean isCjk(int c) {
        return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF)
                || (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B920 && c <= 0x2CEAF)
                || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
    }
}
