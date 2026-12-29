# 03 · Your first prediction

**Objective.** Run one CPU-only prediction on fixed input and check the result against an independently computed reference.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/03-first-inference examples/03-first-inference/FirstInference.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/03-first-inference FirstInference fixture
```

## Expected output

```text
Status: OK
y   FLOAT32 [1, 16, 32]  (16 rows of 32 scores)
top INT32 [1, 16, 1]  (winning index per row)
First row winners: 17, 3, 17, 3, ...
Largest difference from the float64 reference: 4.8e-07 (bound 1e-04)
Winners matching the reference: 16 of 16
PASS: first prediction matches the reference
```

## Explanation

The input file `x.f32` holds 1,024 little-endian float32 values, which `Tensor.of` wraps with shape `[1, 16, 64]`. `predict` copies the input in, runs the model and copies both outputs back. It returns a `Prediction` with a status and the outputs.

The outputs are owned Java copies. They stay valid after the session and model are closed, which happens here at the end of the `try`-with-resources block, session first.

Before anything is loaded, the program checks the fixture files themselves: exactly 1,024 finite inputs, 512 finite reference scores and 16 reference winners between 0 and 31. A file of the wrong size, a NaN or infinity, or an impossible winner is refused with `Fixture rejected:` and exit status 2, whether or not you ran the checksum step. The check uses the fixture's float64 reference, computed independently with NumPy when the fixture was made. Every score must be within 1e-4 of it, the project's acceptance bound for CPU-only, and all 16 winners must match. The observed difference is far smaller, because CPU-only execution keeps float32 throughout.

**Common failure.** `FAIL: prediction status ...`: the request did not match the model. Lesson 07 lists the statuses. `Fixture not found`: run from `npu-work`.

**Next:** [04-execution-policy](../04-execution-policy/README.md).
