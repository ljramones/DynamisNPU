# N0 feasibility: status, 24 December 2026

> **Historical record.** This page is kept as written at N0. Later work superseded its open items. N0.4 ran the Neural Engine arm natively: numerics passed, and placement reached O-5, which is temporal association only. N1 to N3, N4a and N8 then led to the 0.1.0 release. For the current status, see the [README](../../README.md) and §2 of [roadmap revision 0.2](../roadmap/DynamisNPU-Roadmap.md).

**The Java route to Apple Core AI works on the CPU control arm.** The Java runtime loads a Core AI model, specializes it CPU-only, inspects its typed inputs and outputs, submits a run, waits, reads the results and closes. The run goes over JDK 25 FFM, a versioned C ABI and a Swift bridge. Its outputs are bitwise identical to an independent native Swift caller running in its own process. **The Neural Engine arm has not run.** It needs the host's shared accelerator lock and benchmark procedure. Even when it runs, it can establish bridge agreement only: the public Core AI API cannot report placement.

Host: Mac16,5, Apple M4 Max, 128 GB, macOS 27.0.1 (26A434), Xcode SDK 27.2 (26B118), Swift 6.4.2, Temurin JDK 25.0.4. Core AI reports device architecture `h16c`.

## Steps

| Step | State | Evidence |
|---|---|---|
| 1. Verify the public route | Done. The roadmap's N0.1 prior-art review is a draft for review | [inventory](../../evidence/n0/2026-12-24-inventory.json), [prior-art review](N0.1-Prior-Art-Review.md) |
| 2. Prove one Java call | Done for the CPU control arm | [receipt](../../evidence/n0/2026-12-24-cpu-control/receipt.json), `TinyMlpCpuTest` |
| 3. Make placement testable | Record and CPU arm done. Neural Engine arm pending authorization | `PlacementRecord`, `NeuralEngineTest` (disabled by default) |
| 4. Demonstrate safe failure | Done on CPU | `SafeFailureTest`, `LifecycleTest`, `native/tests/abi_check.c` |
| 5. Go/no-go | Bridge feasibility on CPU. Hardware placement unresolved | This document |

## 1. Public route

**Core AI surface.** The SDK ships `CoreAI.framework` as a Swift-only module. It re-exports the `CoreAIRuntime`, `CoreAIAsset`, `CoreAICompiler`, `CoreAICache` and `CoreAICommon` sub-frameworks. There are no C or Objective-C headers, so a Swift bridge with a C ABI is the only route from Java. The calls used are:

- `AIModelAsset`: `isValid`, metadata, and `summary` (functions, typed values, storage types, operation counts).
- `AIModel.specialize(contentsOf:options:)` and `AIModelCache.model(for:options:)`.
- `loadFunction(named:)` and `InferenceFunction.run(inputs:)`.
- `NDArray`, with raw strided views.
- `ComputeUnitKind.availableKinds`, `SpecializationOptions` and `AIModel.deviceArchitectureName`.

**Supported operations** are inventoried per asset, through `AIModelAsset.summary(includingStatistics:)`. The public API has no global list of supported operations, and no per-unit support matrix.

**Placement is not observable in process.** Only the request is public: `SpecializationOptions.allowedComputeUnitKinds` and `preferredComputeUnitKind`. A `loadFunction(named:profiler:…)` overload appears among the framework's exported symbols but not in its public interface, so it is not used.

**The LiteRT Core AI package exposes a standalone asset.** LiteRT-LM's Core AI path unpacks a 1.1 GB `main.aimodel` into its engine cache, and `AIModelAsset` accepts it directly. Without specializing it, the inventory shows:

- **15 stateless functions:** `prefill_128`, `decode` and `verify`, each with cache depths 4,096, 8,192, 12,288, 16,384 and 32,768.
- **Caller-managed KV.** The KV cache goes in as float16 tensors and the new slices come back as outputs.
- **Embeddings as input.** Each function takes float32 embeddings `[1, T, 1536]`, so the token embedding lookup happens outside the asset. Decode and verify return float16 logits over 262,144 entries; prefill returns only KV slices.
- **Mostly int4 storage:** 2.24 billion int4 values, 41 million int8, 1.8 million float16. The graph has about 94,000 constants and 5,511 batch matmuls.
- **Empty licence metadata.**

Direct Core AI loading of that asset is therefore possible. It is not a complete model: tokenizer, embedding table, KV policy and sampling all live outside it. It is not redistributable here. Direct Core AI dispatch and LiteRT dispatch stay separate routes, as the brief requires. The N0 fixture is a small model authored for this repository ([fixtures](../../fixtures/README.md)).

## 2. One Java call

`NpuRuntime.load` → `NpuModel.openSession` → `setInput` → `submit` → `await` → `output` → `close`.

| Record | Value on the CPU control arm |
|---|---|
| Input `x` | float32 `[1, 16, 64]`, Core AI strides `[1024, 64, 1]` elements (row-major), 4,096 bytes |
| Output `y` | float32 `[1, 16, 32]`, strides `[512, 32, 1]`, 2,048 bytes |
| Output `top` | int32 `[1, 16, 1]`, strides `[16, 1, 1]`, 64 bytes |
| Copies per input | 2: Java heap → native scratch, then native scratch → Core AI `NDArray` (bridge) |
| Copies per output | 2: Core AI `NDArray` → native scratch (bridge), then native scratch → Java heap |
| Ownership | The bridge never retains caller memory. Output `NDArray`s belong to the session until its next completed run or release |
| Java vs native Swift | Bitwise identical (`y` SHA-256 `19c6d3c0…`, `top` SHA-256 `dd9d95d6…`) |
| Java vs float64 reference | Max abs 4.8 × 10⁻⁷. All 16 argmax values equal |
| Specialization | `cpu-only`, allowed units `[cpu]`. The second load came from Core AI's cache |

The bridge accepts any stride layout Core AI chooses: inputs are allocated from the function's own `NDArrayDescriptor` and filled with a strided copy when the layout is not row-major. Interleaved layouts are rejected as unsupported in ABI 1.

**Declared tolerance.** The Java route and the native Swift caller, under the same policy, model, input bytes and precision, must be bitwise identical. Both run the same Core AI specialization, so any difference is a bridge defect. The float64 reference is a sanity bound only, at max abs 10⁻⁴ for the CPU arm.

## 3. Placement

`PlacementRecord` keeps the following apart, so that a request is never read as an observation:

- hardware availability
- the requested policy, allowed units and preferred unit
- the specialization source (cache or fresh)
- planned placement, always `unknown`
- observed execution, always `not observed`
- a list of unknowns

A successful call cannot pass placement qualification. Under `prefer-neural-engine`, Core AI may still place any operation on any allowed unit. Evidence of Neural Engine execution must come from outside the process, such as ANE power-rail activity sampled with elevated privilege, and outside the application's privilege boundary.

**Pending: Neural Engine arm.** Run it under the host procedure:

```sh
mvn verify -Ddynamisnpu.neural-engine=true
java --enable-native-access=ALL-UNNAMED -cp target/classes org.dynamisengine.npu.probe.N0Probe \
    --fixture fixtures/tiny-mlp/generated --policy prefer-neural-engine \
    --native-check target/native-tools/npu-native-check --out <evidence-dir>
```

A passing arm is classified as *bridge feasibility only: hardware placement unresolved* until external execution evidence is attached.

## 4. Safe failure

All of these are checked from Java, and the C ABI check covers them again from C:

- **Typed rejections:**
  - `TYPE_MISMATCH` for a wrong element type, including float16 into float32.
  - `SHAPE_MISMATCH` for a wrong rank or dimensions.
  - `INVALID_ARGUMENT` for a byte count that disagrees with the shape.
  - `NOT_FOUND` for an unknown input, output or function.
  - `STATE` for submitting with inputs missing, or waiting with nothing pending.
  - `LOAD_FAILED` for a missing path, a non-asset directory or a plain file.
- **Busy close.** A submitted run must be observed by `await` before its session closes. Closing earlier returns `BUSY` and leaves the session usable. A model refuses to close while sessions from it are open. Concurrent waits on one session are refused.
- **Handles.** The bridge validates every handle against a live registry. A released or wrong-kind handle returns `STATE` or `INVALID_ARGUMENT`; it is never dereferenced. Java handles are idempotent to close and fail with `CLOSED` after close.
- **Recovery and repetition:**
  - A session that rejected bad input runs correctly afterwards.
  - 100 Java load → run → release cycles pass, plus 50 more from C.
  - Two independent sessions on one model do not share inputs or results.
  - 32 sessions on 8 threads produce bitwise-identical outputs.
- **No optional diagnostics in process.** The bridge needs no elevated privilege. Placement observation stays outside the application.

**Known limits:**
- `dnpu_error()` is thread-local, so it must be read on the calling thread before that thread's next bridge call. The Java runtime reads it right after the failing downcall, with no blocking operation in between, so a virtual thread stays on the same carrier for both calls.
- Native handle addresses can be reused after release. The registry catches stale handles only until the address is reused, and Java's closed-state check is the primary guard.

## 5. Go/no-go

| Criterion | CPU control arm | Neural Engine arm |
|---|---|---|
| Native vs Java agreement under the declared tolerance | Pass (bitwise) | Not run |
| Clear ownership | Pass (recorded per value) | Not run |
| Reproducible loading | Pass (asset digests match the fixture manifest; cache reuse recorded) | Not run |
| Safe cleanup | Pass | Not run |
| Explicit placement evidence | Requested only | Requested only. Observation needs external evidence |

**Classification: bridge feasibility, CPU control arm.** Do not integrate with consumers until the Neural Engine arm has run under the host procedure and the placement question has an explicit answer, even if that answer is "unobservable through public APIs".

## Not in N0

- Energy or timing measurements: the probe records neither.
- Zero-copy transfer (`MTLBuffer`, `IOSurface` or FFM heap access).
- Stateful functions and image values.
- The LiteRT-derived Gemma asset as a fixture.
- Other NPU vendors.
