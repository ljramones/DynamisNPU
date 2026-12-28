# 02 · Inspect a model package

**Objective.** Open a model package, list its functions and the name, type and shape of every input and output, and release it without running a prediction.

**Prerequisites.** Steps 1–4 of Getting Started.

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

<!-- output:02 -->

## Explanation

`ModelArtifact.inspect` fixes the package's content identity (`Content SHA-256`) before anything is loaded. Keep the package unchanged while you use it.

`prepare(ComputePolicy.CPU_ONLY)` loads and specializes the model. `Specialization source` says whether Core AI specialized it now (`specialized`) or returned a cached specialization (`cache`); either is normal.

tiny-mlp has one function, `main`. It takes `x`, 16 rows of 64 float32 values, and returns `y`, 16 rows of 32 scores, and `top`, the index of each row's best score as int32. Core AI's argmax keeps the reduced axis, so `top` is `[1, 16, 1]`. A function with no state is stateless: each call depends only on its own inputs.

Planned and observed placement are `unknown`: Core AI offers no public way to report them.

**Common failure.** `Model package not found`: the fixture is missing or the program was started outside `npu-work`. Pass the fixture directory as the first argument if it lives elsewhere.

**Next:** [03-first-inference](../03-first-inference/README.md).
