# 06 · Reusing a session

**Objective.** Reuse one prepared model and session for several inputs, show that the results equal those of fresh sessions, and close resources deterministically.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/06-session-reuse examples/06-session-reuse/SessionReuse.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/06-session-reuse SessionReuse fixture
```

## Expected output

```text
Declared state: none (stateless)
Session closed: true
Input A: reused session equals fresh session bit for bit: true
Input B: reused session equals fresh session bit for bit: true
Input C: reused session equals fresh session bit for bit: true
Input A again after B and C gives the first result: true
Different inputs give different results: true
First score of the first result, read after close: 0.7082424
PASS: reuse gives the same results as fresh sessions
```

## Explanation

Preparing a model and opening a session are the expensive steps; reuse them. tiny-mlp declares no state, so a reused session carries nothing from one call to the next. The input A gives the same result after B and C as before, and each result equals the one a brand-new session gives, bit for bit, under CPU-only execution.

Close in reverse order of opening: sessions, then the model. `try`-with-resources does this. A model refuses to close (`BUSY`) while one of its sessions is open. Results are owned copies and remain readable after everything is closed.

A session may be shared between threads but is used by one owner at a time. A call from another thread meanwhile is refused with `BUSY` and never waits. Use separate sessions for parallel work.

**Common failure.** Keeping a session open forever without closing it, or closing the model first. Use `try`-with-resources.

**Next:** [07-error-handling](../07-error-handling/README.md).
