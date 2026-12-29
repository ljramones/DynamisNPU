# Getting started with DynamisNPU 0.1.0

This guide takes you from the GitHub release to a checked prediction in about ten minutes. You need no Swift, Xcode, Python or knowledge of Core AI. You need an arm64 JDK 25, which you install yourself (macOS does not include one; the tested build is Temurin 25 for macOS aarch64), and `curl`, `tar` and `shasum`, which macOS includes.

DynamisNPU is a stateless Java 25 bridge to Apple Core AI. You can request CPU-only execution, which is enforced, or a Neural Engine preference. Under a preference Core AI decides placement and may use the GPU or the CPU instead. The library cannot tell which processor ran a particular call.

## 1. Check your Mac and JDK

| | Tested | Notes |
|---|---|---|
| Mac | Apple silicon (arm64), Mac16,5 (M4 Max) | Intel Macs are not supported |
| macOS | 27.0.1 (26A434) | The library requires macOS 27; other 27.x releases are untested |
| JDK | Temurin 25.0.4 for arm64 | Install it separately. Other arm64 JDK 25 builds are untested |

```sh
uname -m
sw_vers -productVersion
java -version
javac -version
```

Expect `arm64`, a `27.` version, and `25` from both `java` and `javac`. An `x86_64` result means an Intel Mac or an Intel JDK running under Rosetta; neither works. If `java` is missing or older, install an arm64 JDK 25 and put its `bin` directory first on your `PATH` (for example `export PATH="$(/usr/libexec/java_home -v 25)/bin:$PATH"`).

## 2. Download and verify the release

Create a working directory. Every later command runs in it.

```sh
mkdir npu-work && cd npu-work
BASE=https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0
for f in dynamis-npu-0.1.0.jar dynamis-npu-0.1.0.pom dynamis-npu-0.1.0-sources.jar dynamis-npu-0.1.0-javadoc.jar \
         dynamis-npu-0.1.0-distribution.zip INSTALL.md Example.java SHA256SUMS; do
  curl -fsSLO "$BASE/$f"
done
shasum -a 256 -c SHA256SUMS
```

All seven lines must end in `OK`. Stop if any says `FAILED`: delete the files and download again. The runtime JAR's SHA-256 is `c752adb9c647bce20ca086429a9fcc480984aa463a4931155f0840d252e62b77`.

## 3. Get the examples

The examples live in the [`examples/`](../examples/README.md) directory of the repository. Extract just that directory from the `main` branch:

```sh
curl -fsSLo dynamis-npu-main.tar.gz https://github.com/ljramones/DynamisNPU/archive/refs/heads/main.tar.gz
tar -xzf dynamis-npu-main.tar.gz --strip-components=1 DynamisNPU-main/examples
```

`main` can change after this guide was written. To get exactly the example sources that were qualified with it, use this commit instead of `main` (the library and test model stay pinned to `v0.1.0` either way):

```sh
rev=9826d988f26cd2a4c832985846b8e2f0ddef9046
curl -fsSLo dynamis-npu-examples.tar.gz "https://github.com/ljramones/DynamisNPU/archive/$rev.tar.gz"
tar -xzf dynamis-npu-examples.tar.gz --strip-components=1 "DynamisNPU-$rev/examples"
```

## 4. Get the test model

The examples use **tiny-mlp**, a small Apache-2.0 test model published in the repository at tag `v0.1.0`, in `fixtures/tiny-mlp/generated`. It is a two-layer network that turns 16 rows of 64 numbers into 16 rows of 32 scores, plus the index of the best score in each row. Its float64 reference outputs come with it.

A Core AI model package (`.aimodel`) is a **directory**, not a single file. Keep its files together and unchanged.

```sh
curl -fsSLo dynamis-npu-0.1.0-src.tar.gz https://github.com/ljramones/DynamisNPU/archive/refs/tags/v0.1.0.tar.gz
mkdir fixture
tar -xzf dynamis-npu-0.1.0-src.tar.gz -C fixture --strip-components=4 DynamisNPU-0.1.0/fixtures/tiny-mlp/generated
(cd fixture && shasum -a 256 -c ../examples/fixture.sha256)
```

All seven lines must end in `OK`. Your working directory now holds:

```text
npu-work/
  dynamis-npu-0.1.0.jar        the library, with its native bridge inside
  examples/                    lessons 01 to 09; lesson 10 has its own setup
  fixture/
    tiny-mlp.aimodel/          the model package (a directory)
    x.f32                      the input: 1 x 16 x 64 float32, little-endian
    y.reference.f64            reference scores
    top.reference.i32          reference winners
```

## 5. Run your first prediction

Compile lesson 03 against the library, then run it. The library is a Java module. `--enable-native-access` lets that module call its native bridge; without it JDK 25 prints a warning, and stricter launch settings refuse the call.

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/03 examples/03-first-inference/FirstInference.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/03 FirstInference fixture
```

Expected output:

```text
Status: OK
y   FLOAT32 [1, 16, 32]  (16 rows of 32 scores)
top INT32 [1, 16, 1]  (winning index per row)
First row winners: 17, 3, 17, 3, ...
Largest difference from the float64 reference: 4.8e-07 (bound 1e-04)
Winners matching the reference: 16 of 16
PASS: first prediction matches the reference
```

The last line must be `PASS`. The scores differ from the float64 reference by far less than the bound because CPU-only execution uses float32 arithmetic throughout.

## Next steps

- Work through the lessons in order: [examples/README.md](../examples/README.md).
- For a real pretrained model, [lesson 10](../examples/10-sentence-embeddings/README.md) ranks text by meaning with sentence embeddings. It needs a one-time model preparation step with Python 3.11 (the Java program itself needs no Python) and its own tokenizer JAR, BurrToken 2.2.0, and accepts at most 128 tokens per text.
- To use Maven instead, see [examples/maven-consumer](../examples/maven-consumer/README.md).
- The concepts, rules and limits are in the [Developer Guide](Developer-Guide.md).

## If something goes wrong

| Symptom | Cause and fix |
|---|---|
| `shasum` prints `FAILED` | A download is incomplete or altered. Delete it and download again. Never run an unverified JAR. |
| `Module org.dynamisengine.npu not found` | The `--module-path` does not point at `dynamis-npu-0.1.0.jar`. Run the commands from `npu-work`. |
| `package org.dynamisengine.npu does not exist` | `javac` is missing `--module-path ... --add-modules org.dynamisengine.npu`. |
| `class file has wrong version` or `invalid source release` | The JDK is older than 25. Check `java -version`. |
| `WARNING: A restricted method ... has been called` | Add `--enable-native-access=org.dynamisengine.npu`. Do not disable the JDK's protections globally. |
| `runtime unavailable: UNSUPPORTED_PLATFORM` | Not Apple silicon, not macOS, or an x86_64 JDK. |
| `runtime unavailable: LIBRARY_REJECTED` | The native library inside the JAR does not match its pinned digest. Download the JAR again; do not re-sign or repack it. |
| `Fixture not found` | “Get the test model” was skipped, or the program was started outside `npu-work`. |
| `Fixture rejected: ...` | A fixture file has the wrong size, a NaN or infinite value, or an impossible winner. Delete `fixture/` and repeat “Get the test model”, including its checksum step. |
| `No such file or directory` for a path with spaces | Quote it: `"$HOME/My Projects/npu-work/fixture"`. Every command here works in folders whose names contain spaces when paths are quoted. |
| A status such as `SHAPE_MISMATCH` | The input does not match what the model declares. See lesson 07. |

The embedded native library is ad hoc signed, and the loader checks its SHA-256 before loading it. Re-signing the library or repacking the JAR changes those bytes, so the check fails. Shipping it inside a hardened or notarized macOS application has not been qualified.
