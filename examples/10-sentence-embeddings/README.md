# 10 · Sentence embeddings and semantic search

**Objective.** Turn ordinary English text into sentence embeddings with DynamisNPU 0.1.0 and Apple Core AI, then rank short passages by meaning rather than by shared words.

The example uses [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0). A one-time Python step converts its published weights into a Core AI package. After that the program is plain Java: no Python, PyTorch or network access is needed to run it.

## What you need

| When | Requirement |
|---|---|
| Always | An Apple silicon Mac with macOS 27, an arm64 JDK 25 (tested: Apple M4 Max, macOS 27.0.1, Temurin 25.0.4) |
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
curl -fsSL -o dynamis-npu-main.tar.gz https://github.com/ljramones/DynamisNPU/archive/refs/heads/main.tar.gz
tar -xzf dynamis-npu-main.tar.gz --strip-components=1 DynamisNPU-main/examples/10-sentence-embeddings
```

The checksum line must print `dynamis-npu-0.1.0.jar: OK`. Stop if it does not.

## 2. Prepare the model (once)

```sh
sh examples/10-sentence-embeddings/authoring/fetch-model.sh minilm-source
python3.11 -m venv .venv-authoring
.venv-authoring/bin/python -m pip install --require-hashes --only-binary=:all: -r examples/10-sentence-embeddings/authoring/requirements-authoring.txt
.venv-authoring/bin/python -I -B examples/10-sentence-embeddings/authoring/author.py minilm-source minilm
```

- `fetch-model.sh` downloads five files of the model at a pinned revision (about 92 MB) and checks each SHA-256.
- `author.py` checks `config.json`, reads the weights with NumPy and writes the Core AI package. It never runs the model.
- The result is the folder `minilm`: `minilm-l6-seq128.aimodel` (a directory, about 86 MB), `minilm-l6-seq128.json` (provenance), `vocab.txt` and `NOTICE.txt`.

After this step you may delete `minilm-source`, `.venv-authoring` and `dynamis-npu-main.tar.gz`. Everything below works offline.

## 3. Compile

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/10 examples/10-sentence-embeddings/*.java
```

## 4. First search

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10 \
  SemanticSearch minilm search "How much sun do tomatoes need?"
```

Expected output (from a recorded run; your package digest differs, because each authoring run names Core AI's internal resources differently):

<!-- output:10-search -->

<!-- note:10-search -->

## 5. Your own text

Compare two sentences:

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10 \
  SemanticSearch minilm pair "The restaurant was good." "The restaurant was not good."
```

<!-- output:10-pair -->

<!-- note:10-pair -->

Search your own passages (one per line, `<id><TAB><text>` or just the text, UTF-8):

```sh
printf 'n1\tThe ferry to the island leaves every hour in summer.\nn2\tRemember to water the basil on the balcony.\nn3\tThe team meets on Tuesdays to plan the next release.\n' > my-notes.txt
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10 \
  SemanticSearch minilm search "boat timetable" --corpus my-notes.txt --top 3
```

<!-- output:10-corpus -->

Request the Neural Engine as a preference:

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/10 \
  SemanticSearch minilm search "How much sun do tomatoes need?" --policy prefer-neural-engine
```

<!-- output:10-prefer -->

A preference is not a placement. Core AI may run the model on the Neural Engine, the GPU or the CPU, and DynamisNPU cannot tell which; the receipt says `unknown`. Scores can differ slightly from CPU-only, because other units may compute at lower precision.

## How it works

```text
text ──WordPieceTokenizer──▶ input_ids, attention_mask (int32 [1,128])
     ──NpuSession.predict──▶ last_hidden_state (float32 [1,128,384])     the MiniLM encoder, in Core AI
     ──mean over real tokens, divide by length──▶ unit vector (384)      in Java, once
     ──dot product──▶ cosine similarity                                  ranking, ties by passage id
```

- **Tokenizer** (`WordPieceTokenizer.java`). Reproduces the publisher's uncased BERT tokenizer: control characters are removed, accents stripped, text lowercased, Chinese ideographs separated, words split at whitespace and punctuation, then matched greedily against `vocab.txt` with `##` continuations. The literal spellings `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]` and `[UNK]` in your text are read as those special tokens, as the publisher's tokenizer does.
- **Encoder** (`SentenceEncoder.java`). Inspects the package, refuses one that does not declare the expected inputs and output, prepares it once and reuses one session for every text. Each call copies the IDs and mask in and an owned copy of the output back.
- **Pooling and normalization** happen once, in Java. Padding positions are excluded by the mask. A non-finite value or a zero-length vector is refused rather than compared.
- **Search** (`SemanticSearch.java`). Embeds each passage once per run, then the query. The "Shared words" column and the word-overlap ranking are a deliberately simple lexical comparison, to show what embeddings add.

## Limits

- **Length.** This example accepts at most 128 tokens per text, including `[CLS]` and `[SEP]`; roughly 90 English words. Longer text is refused unless you add `--truncate`, which keeps the first 126 pieces. The model itself accepts 512 positions, and sentence-transformers truncates at 256 by default; 128 is this example's fixed package shape.
- **Language.** The model was trained on English. Other languages, code and heavy jargon give much weaker results. Accents are removed, so *résumé* and *resume* are the same word.
- **Scores.** Similarities are cosines from −1 to 1. They are useful for ranking within one corpus, not as probabilities or as a fixed relevance threshold.
- **Meaning.** Embeddings mix topic and phrasing. Negation, numbers and exact facts are often lost.
- **Characters added to Unicode recently.** Java's character tables are newer than the publisher's. A character assigned in recent Unicode versions (for example U+2E52) can split differently; both versions map it to `[UNK]`.
- **Batch and speed.** One text per call, batch size 1. This example makes no speed or energy claims.

## If something goes wrong

| Message | Cause and fix |
|---|---|
| `expected vocab.txt and minilm-l6-seq128.aimodel in minilm` | Step 2 did not finish, or you ran from another folder. Run from `npu-work`. |
| `package does not declare the MiniLM encoder contract` | The folder holds a different Core AI package. Re-run `author.py`. |
| `Input refused: 140 tokens, more than the example limit of 128` | Shorten the text, or add `--truncate`. |
| `Input refused: text has no tokens` | The text is empty or contains only spaces and control characters. |
| `DynamisNPU runtime unavailable: UNSUPPORTED_PLATFORM` | Not an Apple silicon Mac with macOS 27, or not an arm64 JDK 25. |
| `Module org.dynamisengine.npu not found` | Run from `npu-work`, where `dynamis-npu-0.1.0.jar` is. |
| `model.safetensors: FAILED` from `fetch-model.sh` | The download is incomplete or altered. Delete `minilm-source` and fetch again; never bypass the check. |
| `pip` reports a hash mismatch or no matching distribution | Use Python 3.11 on Apple silicon; the pinned wheels are for that combination. |

## Licences

DynamisNPU is Apache-2.0. The model's weights and vocabulary are Apache-2.0 (see the model card in `minilm-source/README.md` and the generated `NOTICE.txt`). `coreai-core` is BSD-3-Clause and is used only during preparation. Keep `NOTICE.txt` with the converted package if you share it.

## Next

Swap in your own corpus, or embed documents in your own application with `SentenceEncoder`: create one per process, call `embed` for each text, and close it when you are done.
