# 04 · Execution policy

**Objective.** Run the same input CPU-only and with a Neural Engine preference, check each against its bound, and see which restrictions Core AI refuses.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/04-execution-policy examples/04-execution-policy/ExecutionPolicy.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/04-execution-policy ExecutionPolicy fixture
```

## Expected output

```text
cpu-only: fallback permitted false, max difference 4.8e-07 (bound 1.0E-4 + 0.0*|ref|), winners 16/16, observed placement unknown
prefer-neural-engine: fallback permitted true, max difference 4.3e-07 (bound 0.035 + 5.0E-4*|ref|), winners 16/16, observed placement unknown
exclude-gpu: refused with POLICY_REFUSED before loading (enforceable: false)
require-neural-engine: refused with POLICY_REFUSED before loading (enforceable: false)
Equal or close results do not show where the work ran: placement stays unknown.
PASS: both policies within their bounds; unenforceable restrictions refused
```

## Explanation

`CPU_ONLY` is enforced: only the CPU may run the model, at float32 precision. `PREFER_NEURAL_ENGINE` is a preference that permits fallback. Core AI may run any part of the model on the Neural Engine, the GPU or the CPU, possibly at reduced internal precision. Its bound is therefore wider: 0.035 plus 0.0005 times the reference value. All 16 winners must still match.

`EXCLUDE_GPU` and `REQUIRE_NEURAL_ENGINE` name restrictions Core AI cannot enforce. They are refused with `POLICY_REFUSED` before the model is loaded, and never silently weakened to a preference.

**Do not infer placement from results.** Matching or close results do not show where the work ran, and a difference from CPU-only does not prove the Neural Engine was used. The library reports observed placement as `unknown`. Nothing here measures speed.

**Common failure.** Expecting `prefer-neural-engine` to guarantee the Neural Engine. It does not; use `cpu-only` when you need an enforced choice.

**Next:** [05-tensor-memory](../05-tensor-memory/README.md).
