# DynamisNPU examples

Nine short, runnable Java 25 lessons for DynamisNPU 0.1.0. Each lesson is one source file with its own README. Each runs on its own after the shared setup, using only the released JAR and the tiny public test model.

**Setup.** Follow steps 1–4 of [Getting Started](../docs/Getting-Started.md). Run every command from the resulting working directory, `npu-work`.

| Lesson | What it shows |
|---|---|
| [01-hello-npu](01-hello-npu/README.md) | Discover the runtime and bridge; handle an unsupported machine. No model. |
| [02-inspect-model](02-inspect-model/README.md) | Open a model package and list its functions, inputs and outputs, without predicting. |
| [03-first-inference](03-first-inference/README.md) | The quickstart: one CPU-only prediction, checked against the reference. |
| [04-execution-policy](04-execution-policy/README.md) | CPU-only versus a Neural Engine preference, and restrictions that are refused. |
| [05-tensor-memory](05-tensor-memory/README.md) | Caller-owned native memory, strided views, sentinels and copy accounting. |
| [06-session-reuse](06-session-reuse/README.md) | Reuse one session for many inputs; compare with fresh sessions. |
| [07-error-handling](07-error-handling/README.md) | Every documented error outcome, and recovery. |
| [08-execution-receipts](08-execution-receipts/README.md) | Read a prediction's receipt: identity, policy, copies and what stays unknown. |
| [09-performance](09-performance/README.md) | Measure latency honestly: warm-up, a defined timed boundary, median and tail. |
| [maven-consumer](maven-consumer/README.md) | Build lesson 03 with Maven from a local repository. |

**Check all lessons at once.**

```sh
sh examples/verify.sh          # compile each lesson; loads no native code
sh examples/verify.sh --run    # compile, then run each lesson in a fresh JVM
```

`--run` prints `passed` or `FAILED` for each lesson and exits non-zero if any failed. Each lesson's output is kept in `classes/<lesson>.out`.

**What the lessons do not show.** No lesson can show where Core AI ran a prediction: per-call placement is not observable through this library. No lesson makes speed or energy claims. Lesson 09's numbers are illustrative and machine-dependent.

The directories `stateless/` and `placement/` predate these lessons. They are the release qualification's own harnesses, not tutorials.

Ideas for later lessons, outside this set: a pretrained model end to end, converting a model to `.aimodel`, embeddings, and integrating the library into a larger application.
