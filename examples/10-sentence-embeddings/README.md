# 10 · Sentence embeddings and semantic search

**Objective.** Turn ordinary English text into sentence embeddings with DynamisNPU 0.1.0 and Apple Core AI, then rank short passages by meaning rather than by shared words.

The example uses [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0). A one-time Python step converts its published weights into a Core AI package. After that the program is plain Java: no Python, PyTorch or network access is needed to run it.

Text becomes model input through [BurrToken 2.2.0](https://github.com/ljramones/BurrToken/releases/tag/v2.2.0) (Apache-2.0), which reads the publisher's own `tokenizer.json`. BurrToken is this lesson's own dependency, a single JAR on its class path. The DynamisNPU library and lessons 01–09 do not use it.

## What you need

| When | Requirement |
|---|---|
| Always | An Apple silicon Mac with macOS 27, an arm64 JDK 25 (tested: Apple M4 Max, macOS 27.0.1, Temurin 25.0.4), `dynamis-npu-0.1.0.jar` and `burrtoken-2.2.0.jar` (step 1) |
| Once, to prepare the model | Network access to GitHub, Hugging Face and PyPI; Python 3.11 (for example Homebrew's `python@3.11`); about 300 MB of disk |
| Not needed | Xcode, Swift, PyTorch, Maven, a DynamisNPU checkout |

**Working directory:** `npu-work`, a new empty folder. Every command below runs there.

## 1. Get the library and the example

```sh
mkdir npu-work && cd npu-work
base=https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0
curl -fsSLO "$base/dynamis-npu-0.1.0.jar"
curl -fsSLO "$base/SHA256SUMS"
grep ' dynamis-npu-0.1.0.jar$' SHA256SUMS | shasum -a 256 -c
curl -fsSLO https://github.com/ljramones/BurrToken/releases/download/v2.2.0/burrtoken-2.2.0.jar
echo '47daae96fc353b4a13adb3ac051b44c96144722b0e5d8a5a779387b76f33076b  burrtoken-2.2.0.jar' | shasum -a 256 -c
curl -fsSL -o dynamis-npu-main.tar.gz https://github.com/ljramones/DynamisNPU/archive/refs/heads/main.tar.gz
tar -xzf dynamis-npu-main.tar.gz --strip-components=1 DynamisNPU-main/examples/10-sentence-embeddings
```

The two checksum lines must print `dynamis-npu-0.1.0.jar: OK` and `burrtoken-2.2.0.jar: OK`. Stop if either does not. The BurrToken digest is the one published in that release's `SHA256SUMS`.

`main` can change. For exactly the qualified example sources, replace the last two lines with:

```sh
rev=9826d988f26cd2a4c832985846b8e2f0ddef9046
curl -fsSL -o dynamis-npu-examples.tar.gz "https://github.com/ljramones/DynamisNPU/archive/$rev.tar.gz"
tar -xzf dynamis-npu-examples.tar.gz --strip-components=1 "DynamisNPU-$rev/examples/10-sentence-embeddings"
```

## 2. Prepare the model (once)

```sh
sh examples/10-sentence-embeddings/authoring/fetch-model.sh minilm-source
python3.11 -m venv .venv-authoring
.venv-authoring/bin/python -m pip install --require-hashes --only-binary=:all: -r examples/10-sentence-embeddings/authoring/requirements-authoring.txt
.venv-authoring/bin/python -I -B examples/10-sentence-embeddings/authoring/author.py minilm-source minilm
```

- `fetch-model.sh` downloads five files of the model at a pinned revision (about 92 MB) and checks each SHA-256.
- `author.py` checks `config.json`, reads the weights with NumPy and writes the Core AI package. It never runs the model.
- The result is the folder `minilm`: `minilm-l6-seq128.aimodel` (a directory, about 86 MB), `minilm-l6-seq128.manifest` (every package file with its size and SHA-256), `minilm-l6-seq128.json` (the same provenance for people), the publisher's unchanged `tokenizer.json` and `NOTICE.txt`. Keep them together and unchanged.

After this step you may delete `minilm-source`, `.venv-authoring` and the downloaded `.tar.gz` archive. Everything below works offline.

## 3. Compile

```sh
javac --release 25 -cp burrtoken-2.2.0.jar --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/10 examples/10-sentence-embeddings/*.java
```

## 4. First search

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10:burrtoken-2.2.0.jar \
  SemanticSearch minilm search "How much sun do tomatoes need?"
```

Expected output (from a recorded run; your package digest differs, because each authoring run names Core AI's internal resources differently):

```text
Model        sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
Checked      tokenizer.json (pinned SHA-256) and every package file against minilm-l6-seq128.manifest
Tokenizer    BurrToken 2.2.0, pinned definition burr.hf-wordpiece.v3:c8b5ea78…
Package      minilm-l6-seq128.aimodel, content SHA-256 7cbdd60c74805f52502f92a6363bc6dd7ea92f313e56b286f5a3daa60f7f3159
Embedding    384 dimensions; mean pooling and L2 normalization in Java
Limit        128 tokens per text, including [CLS] and [SEP] (longer text is refused; add --truncate to cut it)
Policy       requested cpu-only (enforced)
Corpus       16 passages from corpus.txt (bundled), each embedded once
Query        "How much sun do tomatoes need?" (9 tokens)

Rank  Passage  Similarity  Shared words  Text
   1  p07          0.7043             1  Tomato plants need at least six hours of direct sunlight and regular de…
   2  p01          0.3899             1  Simmer the tomatoes with garlic and olive oil for twenty minutes before…
   3  p08          0.1869             0  Mulch keeps the soil moist and suppresses weeds around young shrubs.
   4  p15          0.1209             0  Heavy rain is expected this afternoon, so take an umbrella if you go ou…
   5  p10          0.1122             1  Adults generally need seven to nine hours of sleep each night.

Ranked by shared words instead: p01 (1), p07 (1), p10 (1), p02 (0), p03 (0)
Similarities are cosines of unit vectors (-1 to 1). They rank passages; they are not probabilities.
Receipt      schema dynamisnpu.prediction/2, status OK, effective policy cpu-only, observed placement unknown
```

Passage p07, about growing tomatoes, comes first although it shares only one word with the query ("need"; *tomato* is not *tomatoes*). Ranked by shared words, the cooking passage p01 and the sleep passage p10 tie with it, and p01 wins the tie. The embedding separates the three clearly: 0.70, 0.39 and 0.11.

## 5. Your own text

Compare two sentences:

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10:burrtoken-2.2.0.jar \
  SemanticSearch minilm pair "The restaurant was good." "The restaurant was not good."
```

```text
Model        sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
Checked      tokenizer.json (pinned SHA-256) and every package file against minilm-l6-seq128.manifest
Tokenizer    BurrToken 2.2.0, pinned definition burr.hf-wordpiece.v3:c8b5ea78…
Package      minilm-l6-seq128.aimodel, content SHA-256 7cbdd60c74805f52502f92a6363bc6dd7ea92f313e56b286f5a3daa60f7f3159
Embedding    384 dimensions; mean pooling and L2 normalization in Java
Limit        128 tokens per text, including [CLS] and [SEP] (longer text is refused; add --truncate to cut it)
Policy       requested cpu-only (enforced)
Text A       "The restaurant was good." (7 tokens)
Text B       "The restaurant was not good." (8 tokens)
Similarity   0.7654
Shared words 3 [restaurant, was, good]
Receipt      schema dynamisnpu.prediction/2, status OK, effective policy cpu-only, observed placement unknown
```

The two sentences mean opposite things, yet their similarity is 0.77. Embeddings capture topic and wording far better than negation, so never use a similarity threshold to decide whether two statements agree.

Search your own passages (one per line, `<id><TAB><text>` or just the text, UTF-8):

```sh
printf 'n1\tThe ferry to the island leaves every hour in summer.\nn2\tRemember to water the basil on the balcony.\nn3\tThe team meets on Tuesdays to plan the next release.\n' > my-notes.txt
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10:burrtoken-2.2.0.jar \
  SemanticSearch minilm search "boat timetable" --corpus my-notes.txt --top 3
```

```text
Model        sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
Checked      tokenizer.json (pinned SHA-256) and every package file against minilm-l6-seq128.manifest
Tokenizer    BurrToken 2.2.0, pinned definition burr.hf-wordpiece.v3:c8b5ea78…
Package      minilm-l6-seq128.aimodel, content SHA-256 7cbdd60c74805f52502f92a6363bc6dd7ea92f313e56b286f5a3daa60f7f3159
Embedding    384 dimensions; mean pooling and L2 normalization in Java
Limit        128 tokens per text, including [CLS] and [SEP] (longer text is refused; add --truncate to cut it)
Policy       requested cpu-only (enforced)
Corpus       3 passages from my-notes.txt, each embedded once
Query        "boat timetable" (4 tokens)

Rank  Passage  Similarity  Shared words  Text
   1  n1           0.4206             0  The ferry to the island leaves every hour in summer.
   2  n3           0.2035             0  The team meets on Tuesdays to plan the next release.
   3  n2          -0.0228             0  Remember to water the basil on the balcony.

Ranked by shared words instead: n1 (0), n2 (0), n3 (0)
Similarities are cosines of unit vectors (-1 to 1). They rank passages; they are not probabilities.
Receipt      schema dynamisnpu.prediction/2, status OK, effective policy cpu-only, observed placement unknown
```

Request the Neural Engine as a preference:

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10:burrtoken-2.2.0.jar \
  SemanticSearch minilm search "How much sun do tomatoes need?" --policy prefer-neural-engine
```

```text
Model        sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
Checked      tokenizer.json (pinned SHA-256) and every package file against minilm-l6-seq128.manifest
Tokenizer    BurrToken 2.2.0, pinned definition burr.hf-wordpiece.v3:c8b5ea78…
Package      minilm-l6-seq128.aimodel, content SHA-256 7cbdd60c74805f52502f92a6363bc6dd7ea92f313e56b286f5a3daa60f7f3159
Embedding    384 dimensions; mean pooling and L2 normalization in Java
Limit        128 tokens per text, including [CLS] and [SEP] (longer text is refused; add --truncate to cut it)
Policy       requested prefer-neural-engine (a preference: Core AI may use another unit)
Corpus       16 passages from corpus.txt (bundled), each embedded once
Query        "How much sun do tomatoes need?" (9 tokens)

Rank  Passage  Similarity  Shared words  Text
   1  p07          0.7043             1  Tomato plants need at least six hours of direct sunlight and regular de…
   2  p01          0.3899             1  Simmer the tomatoes with garlic and olive oil for twenty minutes before…
   3  p08          0.1869             0  Mulch keeps the soil moist and suppresses weeds around young shrubs.
   4  p15          0.1209             0  Heavy rain is expected this afternoon, so take an umbrella if you go ou…
   5  p10          0.1122             1  Adults generally need seven to nine hours of sleep each night.

Ranked by shared words instead: p01 (1), p07 (1), p10 (1), p02 (0), p03 (0)
Similarities are cosines of unit vectors (-1 to 1). They rank passages; they are not probabilities.
Receipt      schema dynamisnpu.prediction/2, status OK, effective policy prefer-neural-engine, observed placement unknown
```

A preference is not a placement. Core AI may run the model on the Neural Engine, the GPU or the CPU, and DynamisNPU cannot tell which; the receipt says `unknown`. Scores can differ slightly from CPU-only, because other units may compute at lower precision.

## How it works

```text
text ──BurrToken (tokenizer.json)──▶ input_ids, attention_mask (int32 [1,128])
     ──NpuSession.predict──▶ last_hidden_state (float32 [1,128,384])     the MiniLM encoder, in Core AI
     ──mean over real tokens, divide by length──▶ unit vector (384)      in Java, once
     ──dot product──▶ cosine similarity                                  ranking, ties by passage id
```

- **Tokenizer** (BurrToken, `SentenceEncoder.loadTokenizer` and `SentenceEncoder.inputs`). BurrToken reads the publisher's `tokenizer.json`, the uncased BERT tokenizer: control characters are removed, accents stripped, text lowercased, Chinese ideographs separated, words split at whitespace and punctuation, then matched greedily with `##` continuations. `SentenceEncoder` asks it for one 128-position frame: `[CLS]`, the pieces, `[SEP]`, then padding with ID 0 and mask 0. The literal spellings `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]` and `[UNK]` in your text are read as those special tokens, as the publisher's tokenizer does. The truncation and padding settings written in `tokenizer.json` are not used; the lesson sets the frame. Token type IDs are always 0, which the package builds in.
- **Checks before loading** (`SentenceEncoder.verify` and `loadTokenizer`). Before any native code or model is loaded, `tokenizer.json` must have the publisher's SHA-256, which is pinned in the Java source. `minilm-l6-seq128.manifest` must name this model, revision, input/output contract and vocabulary, and list every file of the package: the package must contain exactly those regular files with those sizes and SHA-256 digests, and nothing else, with no symbolic links. BurrToken then loads `tokenizer.json` only if its definition has the identity pinned in the Java source (`burr.hf-wordpiece.v3:c8b5ea78…`), and must report that it read the pinned bytes. Anything else is refused with `Assets refused:` and exit status 5.
- **Encoder** (`SentenceEncoder.java`). Inspects the package, refuses one that does not declare the expected inputs and output, prepares it once and reuses one session for every text. Each call copies the IDs and mask in and an owned copy of the output back.
- **Pooling and normalization** happen once, in Java. Padding positions are excluded by the mask. A non-finite value or a zero-length vector is refused rather than compared.
- **Search** (`SemanticSearch.java`). Embeds each passage once per run, then the query. The "Shared words" column and the word-overlap ranking are a deliberately simple lexical comparison, to show what embeddings add.

## Limits

- **Length.** This example accepts at most 128 tokens per text, including `[CLS]` and `[SEP]`; roughly 90 English words. Longer text is refused unless you add `--truncate`, which keeps the first 126 pieces. The model itself accepts 512 positions, and sentence-transformers truncates at 256 by default; 128 is this example's fixed package shape.
- **Language.** The model was trained on English. Other languages, code and heavy jargon give much weaker results. Accents are removed, so *résumé* and *resume* are the same word.
- **Scores.** Similarities are cosines from −1 to 1. They are useful for ranking within one corpus, not as probabilities or as a fixed relevance threshold.
- **Meaning.** Embeddings mix topic and phrasing. Negation, numbers and exact facts are often lost.
- **Tokenizer agreement.** On 3,251 tested inputs (EX-2's 3,209 and 42 more edge cases), BurrToken's IDs, masks, lengths and truncation equal those of the publisher's tokenizer (Hugging Face `tokenizers` 0.23.3) exactly. The tokenizer that earlier versions of this example carried split `ab⹒cd` (U+2E52) differently; that difference is gone.
- **Malformed text.** Text containing an unpaired UTF-16 surrogate is refused (`Input refused: ... MALFORMED_INPUT`) instead of being cleaned silently. Command-line arguments and UTF-8 files cannot contain one, so this can happen only through the Java API.
- **Experimental scope.** BurrToken 2.2.0 reads Hugging Face WordPiece `tokenizer.json` files through its experimental loader, so the example pins both the file's SHA-256 and the definition identity. A different BurrToken version may give that file a different identity, and the example then refuses it: use exactly 2.2.0.
- **What the checks prove.** The model name, revision, tokenizer SHA-256 and definition identity, vocabulary SHA-256 and input/output contract are fixed in the Java source, independently of your machine. The manifest is written on your machine by `author.py`, because each conversion names Core AI's internal files differently. It detects a damaged, incomplete, stale or mixed-up package, but not a deliberate replacement of both the package and its manifest; the contract check after loading still refuses a package with the wrong inputs or outputs. Nothing here proves where the model ran.
- **Batch and speed.** One text per call, batch size 1. This example makes no speed or energy claims.

## If something goes wrong

| Message | Cause and fix |
|---|---|
| `expected tokenizer.json and minilm-l6-seq128.aimodel in minilm` | Step 2 did not finish, you ran from another folder, or `minilm` was made by an earlier version of this example (it has `vocab.txt` instead). Run from `npu-work`, or re-run step 2 into a new folder. |
| `NoClassDefFoundError: org/dynamisengine/burrtoken/...` or `package org.dynamisengine.burrtoken does not exist` | `burrtoken-2.2.0.jar` is not on the class path, or not in `npu-work`. Download it as in step 1 and use the commands exactly as shown. |
| `Assets refused: tokenizer.json is not the pinned tokenizer definition (IDENTITY_MISMATCH ...)` | The class path holds a BurrToken version other than 2.2.0. Use `burrtoken-2.2.0.jar` from step 1. |
| `Assets refused: minilm-l6-seq128.manifest is missing` | The package was made by an older `author.py`, or the manifest was not copied with it. Re-run step 2 into a new folder. |
| `Assets refused: tokenizer.json has SHA-256 ...` | `tokenizer.json` is not the publisher's file at the pinned revision. Re-run step 2; do not edit the tokenizer. |
| `Assets refused: ... differs from its manifest SHA-256`, `... is missing`, `... is not in the manifest` | The package was changed, damaged or mixed with files from another conversion. Re-run step 2 into a new folder. |
| `package does not declare the MiniLM encoder contract` | The folder holds a different Core AI package. Re-run `author.py`. |
| `Input refused: more than the example limit of 128 tokens` | Shorten the text, or add `--truncate`. |
| `Input refused: text has no tokens` | The text is empty or contains only spaces and control characters. |
| `DynamisNPU runtime unavailable: UNSUPPORTED_PLATFORM` | Not an Apple silicon Mac with macOS 27, or not an arm64 JDK 25. |
| `Module org.dynamisengine.npu not found` | Run from `npu-work`, where `dynamis-npu-0.1.0.jar` is. |
| `model.safetensors: FAILED` from `fetch-model.sh` | The download is incomplete or altered. Delete `minilm-source` and fetch again; never bypass the check. |
| `pip` reports a hash mismatch or no matching distribution | Use Python 3.11 on Apple silicon; the pinned wheels are for that combination. |

## Licences

DynamisNPU is Apache-2.0. BurrToken is Apache-2.0; its JAR carries its own notices, including the Unicode License for its character data. The model's weights and tokenizer are Apache-2.0 (see the model card in `minilm-source/README.md` and the generated `NOTICE.txt`). `coreai-core` is BSD-3-Clause and is used only during preparation. Keep `NOTICE.txt` with the converted package if you share it.

## Rolling back

Earlier versions of this example carried their own tokenizer and needed no BurrToken. To use one, follow its README in a new, empty folder, for example the previously qualified revision `9826d988f26cd2a4c832985846b8e2f0ddef9046` (`https://github.com/ljramones/DynamisNPU/tree/9826d988f26cd2a4c832985846b8e2f0ddef9046/examples/10-sentence-embeddings`). Its `minilm` folder holds `vocab.txt` instead of `tokenizer.json`, so the two versions' prepared folders are not interchangeable; re-run its step 2. Lessons 01–09 are unaffected either way.

## Next

Swap in your own corpus, or embed documents in your own application with `SentenceEncoder`: create one per process, call `embed` for each text, and close it when you are done. Your application then needs `burrtoken-2.2.0.jar` on its class path too.

The `pair` command embeds each text on its own. It does not use BERT's two-sentence input, so BurrToken's rules for sentence pairs (including an empty second text) do not apply here.
