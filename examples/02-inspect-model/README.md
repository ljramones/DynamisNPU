# 02 · Inspect a model package

**Objective.** Open a model package, list its functions and the name, type and shape of every input and output, and release it without running a prediction.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/02-inspect-model examples/02-inspect-model/InspectModel.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/02-inspect-model InspectModel fixture
```

## Expected output

```text
Package tiny-mlp.aimodel contains: main.hash, main.mlirb, metadata.json
Content SHA-256: b34172156b55027c8810642afd624381b38b0f46e7d3f016e8ebd2acbf780534
Function main:
  input  x  FLOAT32 [1, 16, 64]  (1024 elements, 4096 bytes)
  output y  FLOAT32 [1, 16, 32]  (512 elements, 2048 bytes)
  output top  INT32 [1, 16, 1]  (16 elements, 64 bytes)
  state  none (stateless)
Requested policy: cpu-only, enforced restriction: cpu-only, fallback permitted: false
Specialization source: cache
Planned placement: unknown, observed placement: unknown
Model closed. No prediction was submitted.
```

## Explanation

`ModelArtifact.inspect` fixes the package's content identity (`Content SHA-256`) before anything is loaded. Keep the package unchanged while you use it.

`prepare(ComputePolicy.CPU_ONLY)` loads and specializes the model. `Specialization source` says whether Core AI specialized it now (`specialized`) or returned a cached specialization (`cache`); either is normal.

tiny-mlp has one function, `main`. It takes `x`, 16 rows of 64 float32 values, and returns `y`, 16 rows of 32 scores, and `top`, the index of each row's best score as int32. Core AI's argmax keeps the reduced axis, so `top` is `[1, 16, 1]`. A function with no state is stateless: each call depends only on its own inputs.

Planned and observed placement are `unknown`: Core AI offers no public way to report them.

**Common failure.** `Model package not found`: the fixture is missing or the program was started outside `npu-work`. Pass the fixture directory as the first argument if it lives elsewhere.

**Next:** [03-first-inference](../03-first-inference/README.md).
