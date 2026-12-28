# 09 · Measuring latency

**Objective.** Measure prediction latency carefully: separate setup and the first call from steady calls, warm up, bound the repetitions, consume every result and report median and tail.

**Prerequisites.** Steps 1–4 of Getting Started.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/09-performance examples/09-performance/Performance.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/09-performance Performance fixture
```

## Expected output

<!-- output:09 -->

## Explanation

**Timed boundary:** from just before `session.run(inputs)` to just after it returns. That covers copying the input in, the model call and copying both outputs back to the Java heap. Loading the model, opening the session and checking results are outside it. The clock is `System.nanoTime()`, which is monotonic.

Setup and the first call are reported separately because they include one-time work. Up to 50 warm-up calls follow, then the timed calls (200 by default; pass a count from 10 to 10,000 as the second argument). Every result is checked against the reference winners, so nothing is optimized away and a wrong result fails the run.

**The numbers are illustrative.** They vary with the machine, its load, power state and thermal state, and between runs. They carry no threshold and rank no device. The default policy is `cpu-only`. A third argument selects another policy (for example `prefer-neural-engine`), but even then the run cannot show where the work ran.

**Common failure.** Timing a single call, or including model preparation in per-call latency.

**Next:** the [Developer Guide](../../docs/Developer-Guide.md), or build with [Maven](../maven-consumer/README.md).
