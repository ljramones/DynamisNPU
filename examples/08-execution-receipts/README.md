# 08 · Reading a receipt

**Objective.** Read the receipt that every prediction returns, and tell what it establishes from what stays unknown.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/08-execution-receipts examples/08-execution-receipts/ExecutionReceipts.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/08-execution-receipts ExecutionReceipts fixture
```

## Expected output

```text
Schema:          dynamisnpu.prediction/2
Status / stage:  OK / complete
Invocation id:   a UUID, different for each call (checked)
Library commit:  ad5823200f98fbc955374aba3dc5aade15b2f901
Library JAR:     c752adb9c647bce20ca086429a9fcc480984aa463a4931155f0840d252e62b77
Native bridge:   b08cb133c1044ab2f534a68e5095e77ca6171a206d28a5835b3bafe53cd909cb (ABI 2)
Model content:   b34172156b55027c8810642afd624381b38b0f46e7d3f016e8ebd2acbf780534
Function:        main
Policy:          requested cpu-only, effective cpu-only
Placement:       permitted [cpu], planned unknown, observed unknown, evidence none
Neural Engine attribution: unmet
Copies:          3 transfers, 6208 logical bytes, 6208 B copied by Java, 6208 B copied by the bridge
Timing clock:    java.lang.System.nanoTime in ns; device execution time unknown
Receipt:         6540 characters, SHA-256 f3f36afe78564e92fd2f28cf10f5e64876ff62f0a773e981dc829104cb97565c
Contains your home directory path: false
PASS: receipt recognized and read; placement reported as unknown
```

## Explanation

`Prediction.receiptJson()` is a JSON document in schema `dynamisnpu.prediction/2`. Check the schema before reading anything else. Store unknown schemas unchanged, as opaque evidence. If you keep receipts, keep the original text; `receiptSha256()` is its digest.

The receipt establishes the call's own UUID, the exact library commit, JAR and native bridge digests, the model's content digest, the requested and effective policy, and the copies made at the bridge boundary. It holds no input or output values; the default profile records only names, types, shapes and sizes.

It cannot establish where the call ran. `observed_placement` stays `unknown`, and asking for attributable Neural Engine evidence gives `unmet`. Core AI's queue and device times are unknown too. The receipt contains no home-directory path.

This lesson reads fields with a short regular expression, which suits this one known document. Use a real JSON parser in your own code.

**Common failure.** Treating `requested` as evidence of placement. A policy is a request.

**Next:** [09-performance](../09-performance/README.md).
