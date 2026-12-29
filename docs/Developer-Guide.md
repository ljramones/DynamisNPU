# DynamisNPU 0.1.0 Developer Guide

This guide explains the concepts, rules and limits behind the [examples](../examples/README.md). Start with [Getting Started](Getting-Started.md) if you have not run a prediction yet. The Javadoc JAR from the release documents every public type.

## What DynamisNPU is

DynamisNPU is a stateless JDK 25 Java bridge to Apple Core AI. It loads a Core AI model package (`.aimodel`), runs its functions on tensors you supply, and returns owned copies of the results together with a receipt.

- **CPU-only execution is enforceable.** A Neural Engine preference is only a preference: Core AI controls placement and may fall back to the GPU or the CPU.
- **Placement is not observable.** The library cannot identify the processor that ran a particular call.
- **Calls are stateless.** `predict` refuses a function that declares state (`UNSUPPORTED`).
- **Version 0.1.0 makes no speed or energy claims.**

## Platform and distribution

- **Tested configuration:** an Apple M4 Max Mac (Mac16,5), macOS 27.0.1 (26A434) and Temurin 25.0.4 for arm64. macOS does not include a JDK: install an arm64 JDK 25 separately. The native library requires macOS 27 on Apple silicon; other macOS 27 releases, Macs and JDK 25 builds are untested.
- **Distribution:** [GitHub Releases](https://github.com/ljramones/DynamisNPU/releases/tag/v0.1.0), with SHA-256 checksums and no detached signatures. The library is not on Maven Central. Verify every download with `SHA256SUMS` before use.
- **Native library:** the runtime JAR carries one arm64 library. At startup it is extracted into a private temporary directory, its SHA-256 is checked against the digest pinned in the JAR, and the directory is removed when the JVM exits normally. The library is ad hoc signed. Re-signing it, or repacking the JAR, changes the bytes and the check fails. Bundling the library in a hardened or notarized macOS application has not been qualified.
- **Dependencies:** none. The module requires only `java.base`. The native library links macOS system libraries and frameworks, none of which is redistributed. It includes compiler-embedded portions of the Swift runtime under Swift's Runtime Library Exception (see `docs/release/0.1.0/RIGHTS.md` at the tag).
- **Reproducibility:** the release bytes are reproducible from tag `v0.1.0` only with the recorded toolchain (Xcode 27.2, Swift 6.4.2, Maven 3.10.3, Temurin 25.0.4).

## Adding the library to an application

The JAR is the module `org.dynamisengine.npu`. It exports the single package `org.dynamisengine.npu`.

- **An application on the class path:** put the JAR on the module path, add the module, and grant it native access.

  ```text
  java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
       --enable-native-access=org.dynamisengine.npu -cp app.jar com.example.Main
  ```

- **A modular application:** declare `requires org.dynamisengine.npu;` and keep `--enable-native-access=org.dynamisengine.npu`.
- **Native access:** grant it to the library's module only, never with `ALL-UNNAMED` or a global switch. Without it JDK 25 prints a warning, and stricter launch settings refuse the native call.
- **Maven:** install the four released files into a local repository and depend on `org.dynamisengine:dynamis-npu:0.1.0`. See [examples/maven-consumer](../examples/maven-consumer/README.md) and the release's `INSTALL.md`.

## Lifecycle

```text
NpuRuntime            discovery: isAvailable(), unavailableReason(), libraryIdentity(), runtimeInfoJson()
ModelArtifact         inspect(path): content identity of the package, before loading
  └─ NpuModel         prepare(policy): loaded and specialized for one policy          (close last)
       └─ NpuSession  openSession(function): one function's inputs and results        (close first)
            predict(inputs) -> Prediction (outputs, status, receipt)
```

- **Use `try`-with-resources.** A model refuses to close (`BUSY`) while one of its sessions is open. A call after `close()` throws `CLOSED`. `close()` is idempotent.
- **Reuse is cheap.** Preparing a model and opening a session are the expensive steps; reuse them for many calls (lesson 06).
- **Keep the package unchanged.** Do not modify the `.aimodel` directory after `inspect`. `NpuRuntime.load(path, policy)` also loads a package, but without the artifact identity.

## Compute policies

| Policy | Accepted | Meaning |
|---|---|---|
| `CPU_ONLY` | yes | Enforced: only the CPU is permitted. |
| `DEFAULT`, `PREFER_CPU`, `PREFER_GPU`, `PREFER_NEURAL_ENGINE` | yes | Preferences. Core AI may use any available unit. |
| `EXCLUDE_GPU`, `REQUIRE_NEURAL_ENGINE` | no | Core AI cannot enforce them, so they are refused with `POLICY_REFUSED` before loading and never weakened to a preference. |

- **The CPU-only alternative.** If your requirement is "not the GPU", `ModelArtifact.prepareCpuOnlyAlternative(ComputePolicy.EXCLUDE_GPU)` gives a CPU-only model. It requires your explicit consent through that call.
- **Results under a preference** may differ slightly from CPU-only, because Core AI may compute at reduced internal precision. Compare them with a tolerance (lesson 04), and never infer placement from them.

## Tensors

- **Creating tensors.** `Tensor.of(type, shape, bytes)` copies the bytes, which must be little-endian and in C (row-major) order, exactly element count × element size long. `Tensor.ofFloat32` and `Tensor.ofInt32` take Java arrays.
- **Outputs are owned copies.** They remain valid after the session and model are closed.
- **Matching the model.** Every input must match the model's declared type and shape. A dynamic dimension accepts any positive size. A declared type that ABI 2 cannot transfer is `UNSUPPORTED`.

## Caller-owned memory (`TensorView`)

`TensorView` describes elements in a `MemorySegment` you own (lesson 05).

- **Layout.** Strides and the offset are in bytes and must be multiples of the element size. The view must fit inside its segment.
- **Input views.** `setInput(name, view)` gathers the view into a private staging area. After it returns you may change or free the memory. Input views may repeat elements.
- **Output views.** `readOutput(name, view)` writes only the view's elements. An output view must be writable, alive and non-overlapping.
- **Released memory.** A view over memory whose arena is closed is refused with `INVALID_ARGUMENT` before any native call.
- **Interrupted copies.** If another thread closes the arena *during* an output copy, the call fails with `INVALID_ARGUMENT`. Elements written before the close stay written, as a prefix in row-major order, and the ledger counts them as partial. Read the output again into valid memory; it is kept until the next run.
- **Every transfer is a copy.** There is no zero-copy path. `NpuSession.transferLedger()` counts Java-side movements by binding, direction and route. Copies inside Core AI are not counted.
- **Size limit.** One transfer may carry at most 2,147,483,639 bytes.

## Three ways to run

| Call | On a bad request | Notes |
|---|---|---|
| `predict(inputs)` | Returns a `Prediction` with a status and no outputs | Validates the whole request first, writes every input, returns outputs and a receipt. |
| `run(inputs)` | Throws `NpuException` | Same validation and atomicity; no receipt. Used for timing in lesson 09. |
| `setInput`, `submit`, `await`, `output`, `readOutput` | Throws `NpuException` | Low-level steps. An input stays installed until set again, so a sequence may reuse inputs; after a failure, set every input again before `submit`. |

## Errors

Switch on `NpuException.code()`; the message text is not a stable interface. Lesson 07 shows each case.

| Code | Typical cause |
|---|---|
| `INVALID_ARGUMENT` | Missing input, an input given twice, byte count not matching the shape, released or foreign-thread memory |
| `NOT_FOUND` | A function, input or output name not declared exactly (names are case-sensitive) |
| `TYPE_MISMATCH`, `SHAPE_MISMATCH` | Input type or shape differs from the declaration |
| `UNSUPPORTED` | A declared type ABI 2 cannot transfer, a stateful function, or a transfer above the size limit |
| `POLICY_REFUSED` | `EXCLUDE_GPU` or `REQUIRE_NEURAL_ENGINE` |
| `BUSY` | Another thread owns the session, or a model is closed while its sessions are open |
| `CLOSED` | A call on a closed session or model |
| `EXECUTION_FAILED` | Core AI reported a failed run |
| `LOAD_FAILED` | The package could not be inspected or loaded |
| `UNSUPPORTED_PLATFORM`, `BRIDGE_UNAVAILABLE`, `ABI_MISMATCH`, `LIBRARY_REJECTED` | Reported by `NpuRuntime.unavailableReason()` when the runtime cannot be used |

## Threads

Models and sessions may be shared between threads, but a session has one owner at a time. A call from another thread while it is busy is refused at once with `BUSY`; it never waits and never interleaves. A multi-step low-level sequence is not one operation: serialize it yourself or use `run`/`predict`. Use separate sessions for parallel work.

## Receipts

Every `predict` returns a JSON receipt (lesson 08).

- **Check the schema first.** Before interpreting any field, check that `schema` is `dynamisnpu.prediction/2`. Keep unknown schemas unchanged, as opaque evidence.
- **What it records:** the invocation UUID, the library commit, the JAR and bridge digests, the model's content digest, the requested and effective policy, input and output descriptions, and the copies made.
- **Payloads.** With `Prediction.Profile.DEFAULT` the receipt holds no payload information. `Prediction.Profile.DIAGNOSTIC` adds a SHA-256 of each input and output.
- **What stays unknown:** the observed placement, queue time and device time. `evidenceOutcome(ATTRIBUTABLE_NEURAL_ENGINE)` is `unmet`.
- **Storage.** Store the original text; `receiptSha256()` is its digest.

## Measuring performance

Follow lesson 09:

- Use a monotonic clock and define the timed boundary.
- Warm up, and keep setup and the first call apart from steady calls.
- Bound the repetitions, consume every result, and report the median and the tail.

The numbers depend on the machine and its state. Do not compare policies or devices from them, and do not read placement into them.

## Troubleshooting

See the table at the end of [Getting Started](Getting-Started.md#if-something-goes-wrong). Never work around a failed checksum or a `LIBRARY_REJECTED` result, and never disable the JDK's native-access or macOS code-signing protections.

## Not covered by 0.1.0

- Stateful models.
- Pretrained models, conversion to `.aimodel` and embeddings as library features. [Lesson 10](../examples/10-sentence-embeddings/README.md) is one worked example outside the library: a one-time Python 3.11 conversion of all-MiniLM-L6-v2, then plain Java at run time, with the publisher's tokenizer read by its own dependency BurrToken 2.2.0 and a fixed limit of 128 tokens per text.
- Device attribution.
- Hardened or notarized app bundles.
- Maven Central distribution.
- Configurations other than the one tested.
