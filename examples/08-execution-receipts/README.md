# 08 · Reading a receipt

**Objective.** Read the receipt that every prediction returns, and tell what it establishes from what stays unknown.

**Prerequisites.** Steps 1–4 of Getting Started.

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

<!-- output:08 -->

## Explanation

`Prediction.receiptJson()` is a JSON document in schema `dynamisnpu.prediction/2`. Check the schema before reading anything else. Store unknown schemas unchanged, as opaque evidence. If you keep receipts, keep the original text; `receiptSha256()` is its digest.

The receipt establishes the call's own UUID, the exact library commit, JAR and native bridge digests, the model's content digest, the requested and effective policy, and the copies made at the bridge boundary. It holds no input or output values; the default profile records only names, types, shapes and sizes.

It cannot establish where the call ran. `observed_placement` stays `unknown`, and asking for attributable Neural Engine evidence gives `unmet`. Core AI's queue and device times are unknown too. The receipt contains no home-directory path.

This lesson reads fields with a short regular expression, which suits this one known document. Use a real JSON parser in your own code.

**Common failure.** Treating `requested` as evidence of placement. A policy is a request.

**Next:** [09-performance](../09-performance/README.md).
