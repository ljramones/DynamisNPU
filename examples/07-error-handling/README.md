# 07 · Errors and recovery

**Objective.** See the exact documented outcome of each kind of mistake, and show that the session recovers and never returns a stale result.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Get the test model”.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/07-error-handling examples/07-error-handling/ErrorHandling.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/07-error-handling ErrorHandling fixture
```

## Expected output

```text
byte count that does not fit the shape               IllegalArgumentException
prepare with require-neural-engine                   POLICY_REFUSED
open an undeclared function                          NOT_FOUND
valid request                                        OK
missing input                                        INVALID_ARGUMENT
undeclared extra input z                             NOT_FOUND
int32 data for a float32 input                       TYPE_MISMATCH
shape [1, 16, 32] for [1, 16, 64]                    SHAPE_MISMATCH
setInput on X (wrong case)                           NOT_FOUND
read an undeclared output                            NOT_FOUND
close the model while a session is open              BUSY
recovery: a different input gives a different result true
recovery: the first input gives the first result again true
predict on a closed session                          CLOSED
PASS: every error gave its documented outcome and the session recovered
```

## Explanation

`predict` turns a refused request into a status with **no outputs**; it never returns a previous result. The lower-level calls throw `NpuException`; switch on `e.code()`, not on the message text.

| Mistake | Outcome |
|---|---|
| Bytes that do not fit the shape | `IllegalArgumentException` from `Tensor.of`, before any native call |
| `REQUIRE_NEURAL_ENGINE` or `EXCLUDE_GPU` | `POLICY_REFUSED`, before the model is loaded |
| Unknown function, input or output name (exact and case-sensitive) | `NOT_FOUND` |
| A required input not given | `INVALID_ARGUMENT` |
| Wrong element type | `TYPE_MISMATCH` |
| Wrong shape | `SHAPE_MISMATCH` |
| Closing a model whose session is open | `BUSY`; the model stays open |
| Any call on a closed session or model | `CLOSED` |

After refusals the same session accepts valid requests again, and each call uses only its own inputs. A different input gives a different result, and the first input gives the first result again.

**Common failure.** Catching `NpuException` and retrying without looking at `code()`. `BUSY`, `CLOSED` and input mistakes need different responses.

**Next:** [08-execution-receipts](../08-execution-receipts/README.md).
