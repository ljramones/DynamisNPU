# DynamisNPU — Project concept

| Document | Value |
|---|---|
| Revision | 0.1 · 24 December 2026 |
| Status | Proposed for architectural review |
| Intended repository location | `docs/concept/DynamisNPU-Concept.md` |
| Initial target | JDK 25 · macOS 27 or later · Apple Silicon · Apple Core AI |
| First qualification host | MacBook Pro, M4 Max, 128 GB unified memory |
| Related projects | DynamisGPU, DynamisMLKernels, ExpressoInference (EI), NNJava |

## 1. Purpose

DynamisNPU gives Java applications a way to run a compatible model through a public neural processing unit (NPU) framework and find out what happened. An application supplies a prepared model artifact, input tensors and an execution policy. It receives output tensors and an account of the execution, including any limits on what the runtime could observe.

The immediate opportunity is to use the Apple Neural Engine (ANE) alongside existing Metal workloads. A Java application could run a passage reranker while EI generates text on the GPU. NNJava could compare a trained model with an exported inference artifact on the same Mac. Both applications need the same model loading, tensor handling and execution evidence. Neither should have to manage Swift objects or native pointers.

The central design decision is to **make the prepared model function the unit of execution**. DynamisGPU exposes GPU resources and dispatch. DynamisNPU asks a platform framework to specialize and execute a model function. The framework can divide that work among processors. This difference determines the API, ownership boundaries and claims the library can support.

## 2. Motivation and evidence

The December 2026 ANE-1 study compared two LiteRT paths with distinct Gemma 4 E2B artifacts on an M4 Max. In the morning energy pass, each recorded request processed 16,000 native input IDs and generated 128 IDs. The two paths favored different parts of the request.

| Morning pass, median of ten requests per path | Metal | Core AI |
|---|---:|---:|
| Submission to first visible text chunk | 4.806 s | 3.749 s |
| Native decode throughput | 101.9 IDs/s | 44.6 IDs/s |
| Submission to completion | 6.043 s | 6.567 s |

Core AI delivered visible output about a second earlier. Metal completed the fixed workload about half a second earlier. For a reader waiting for an answer to begin, the first difference matters. For a batch job, the second may matter more.

**Energy remains a research question.** The frozen analysis accepted zero energy observations. A post hoc reconstruction of five complete blocks estimated a 13.22× Metal/Core AI ratio in above-idle CPU, GPU and ANE rail energy. The original timestamp coverage check failed and sampler authorization failed before the final block. Both paths produced truncated answers. The observations do not establish equal answer quality, exclusive hardware placement, battery savings or a speedup available to EI.

These figures come from the morning pass alone. The separate overnight study and forthcoming research report should be cited when available. No ANE-1 figure is a DynamisNPU performance claim or release target.

## 3. Scope

The library should let a JDK 25 caller do six things.

1. Discover which backend, hardware targets and execution features are available on the current host.
2. Inspect a compatible artifact’s functions, tensor signatures, supported shapes and state requirements before committing substantial resources.
3. Prepare a model for an explicit execution preference, distinguish preparation from execution and reuse compatible prepared assets.
4. Supply validated inputs, invoke a function, retrieve outputs and release resources predictably.
5. Isolate mutable state between sessions and report what can be reset, exported or shared.
6. Obtain an execution receipt that distinguishes caller intent, framework decisions, measured activity and unknowns.

A general Java application can use DynamisNPU independently. Language-model tokenization, chat rendering, sampling, document retrieval, model training and request scheduling remain consumer responsibilities. Version 1 should not promise arbitrary ANE kernel programming, automatic conversion of arbitrary models, transparent GPU substitution or cross-device numerical identity.

## 4. Responsibilities across the five projects

| Project | Owns | Boundary with DynamisNPU |
|---|---|---|
| **DynamisNPU** | Java-facing model execution, platform bindings, artifact compatibility, specialization, tensor bindings, session state, completion and execution evidence | Runs a named function under a declared policy. Reports unsupported requests and observable fallback. |
| **DynamisGPU** | GPU device and resource management, buffers, command recording, submission, synchronization and GPU diagnostics | Supplies GPU resources and completion guarantees when explicitly interoperating. Its Metal command encoders remain independent of the NPU runtime. |
| **DynamisMLKernels** | Reusable mathematical operations, kernel implementations, supported layouts, numerical contracts and reference tests | Owns any shared, explicitly implemented conversion or comparison kernel. A platform compiler’s internal operations remain outside its contract unless separately qualified. |
| **ExpressoInference** | Inference semantics, model compatibility, tokenizer integration, chat rendering, prefill, decode, KV policy, sampling, speculative commit and rollback, streaming and replay | Selects an approved model function and determines whether its results are acceptable for a request. Combines runtime receipts with engine context. |
| **NNJava** | Model definition, tensors for learning, autodiff, optimization, training, checkpoints, export semantics and reference outputs | Provides an export candidate and test vectors. Decides whether the target artifact preserves the trained model’s intended behavior. |

### Dependency direction

The arrows show proposed calls or dependencies. Existing GPU execution remains available independently. Optional integrations are marked explicitly.

```mermaid
flowchart TD
    App[Standalone Java application] --> NPU[DynamisNPU]
    EI[ExpressoInference] -. optional .-> NPU
    NN[NNJava] -. optional .-> NPU
    EI --> MLK[DynamisMLKernels]
    NN --> MLK
    MLK --> GPU[DynamisGPU]
    EI --> GPU
    NPU --> FFM[JDK 25 FFM and native bridge]
    FFM --> Apple[Apple Core AI]
    Apple --> Devices[Framework-selected compute units]
```

The diagram omits unrelated dependencies. DynamisNPU core should build and run without the other four projects. Consumer-side adapters translate existing tensor descriptions at the boundary. A future GPU interoperability module may depend on both runtimes. Keep it outside their cores to avoid circular dependencies.

### Decisions where ownership can be confused

| Question | Decision |
|---|---|
| Core AI schedules an operation on the GPU. Who owns that dispatch? | Core AI controls its own execution. DynamisNPU reports available evidence. DynamisGPU owns only commands submitted through its own APIs. |
| An exported model needs a different layout. Who converts it? | NNJava or the model producer owns export-time graph changes. DynamisNPU handles declared binding conversions. DynamisMLKernels owns a reusable custom GPU conversion if one is commissioned. |
| Who owns the KV cache? | EI owns the meaning of positions, visibility and committed tokens. DynamisNPU owns the lifetime of opaque state created by its backend. EI can only reuse or transfer state through capabilities the backend actually exposes. |
| Who chooses an energy-saving route? | The application or EI chooses among qualified alternatives. DynamisNPU supplies capability and execution evidence. Benchmark tools own power sampling and measurement qualification. |
| Who handles an incompatible model? | DynamisNPU rejects an unsupported artifact or signature. The caller decides whether to use an explicitly approved alternative. No model substitution occurs inside the library. |

## 5. The proposed Java experience

The first backend uses JDK 25’s Foreign Function and Memory API through a small versioned C ABI implemented by a Swift bridge to Core AI. Java callers work with model descriptions, tensor views, sessions, results and receipts. Swift, framework objects and platform-specific errors stay behind the bridge. Native access requirements must be documented and scoped to the bridge. Ordinary inference should require no administrator privileges.

A typical interaction follows this sequence.

1. **Discover.** The caller checks backend availability and features. On unsupported systems, discovery returns an actionable reason without forcing other application paths to fail.
2. **Inspect and prepare.** The caller identifies a trusted artifact and function. DynamisNPU validates the signature and records the model digest, backend, policy and specialization identity. The caller can distinguish a fresh preparation, an observed cache hit and an unknown cache outcome.
3. **Bind and execute.** Validate element type, dimensions, dynamic bounds, strides, byte range, alignment, mutability and lifetime. Begin with explicit copies and a synchronous call. Add asynchronous work only with defined completion and ownership semantics.
4. **Consume and close.** Return results with a receipt. Closing a session must not free storage still in use. A cancellation request and confirmed native completion are distinct events. Failed or uncertain state is discarded unless safe recovery is demonstrated.

An immutable prepared model may be shared when the backend permits it. Mutable state belongs to an execution session. A stateful session starts with one in-flight invocation unless the backend explicitly supports stronger guarantees. Reuse across requests requires a verified reset or a fresh session.

## 6. Execution evidence and fallback

Apple’s public specialization options support compute-unit preferences. A preferred Neural Engine can still allow operations to run elsewhere. A caller needs to know how much evidence supports each claim.

| Evidence | What it can establish | What it cannot establish alone |
|---|---|---|
| Available | The host exposes a compute-unit kind | A particular model can use it |
| Requested | The caller selected a policy | The framework honored it |
| Planned | The backend reports an intended assignment | Actual execution of this invocation |
| Observed | A trace, event or counter gives evidence within a stated scope | Exclusive placement beyond that scope |
| Unknown | Required evidence was unavailable | Success or failure of placement |

Report these as separate fields. A preference may permit fallback. If a caller forbids GPU work because EI is occupying the GPU, a mere ANE preference is insufficient. When the backend cannot enforce that restriction, reject the request before submission. A later diagnostic cannot undo interference with an existing workload.

A receipt should identify the model and function, backend and bridge versions, relevant OS and hardware identity, requested and effective policy, observed fallback, tensor layout, preparation and execution intervals, known copies, completion and evidence source. Mark hidden internal transfers unknown. Exclude raw prompts and tensor contents by default. The caller owns authorization, audit retention and any user-facing explanation.

## 7. Model formats, memory and numerical behavior

**Model formats.** Start with a small, licensed Core AI model and a native Swift reference. Apple documents the `.aimodel` format. The ANE-1 LiteRT-LM packages are separate artifacts. Their use through LiteRT does not establish direct Core AI loadability. GGUF support in EI also conveys no NPU compatibility. Model conversion and calibration require independent provenance and qualification.

**Memory.** Unified physical memory can make sharing possible. It does not guarantee a compatible tensor representation or eliminate framework copies. For each buffer, identify the allocator, writer, readers, synchronization point and release authority. Permit a zero-copy claim only for the specific boundary demonstrated. Report explicit copies, reformats and opaque internal movement separately.

**Numerics.** Compare Java and Swift on the same artifact and settings to isolate bridge correctness. Compare the exported model with its original reference separately to measure conversion and execution drift. Define tolerances and adverse cases before evaluation. An exact EI request must retain its existing qualified path unless the candidate independently satisfies the applicable contract. Existing frozen captures and contract v2 remain unchanged.

## 8. First applications and the harder handoff

### Independent inference alongside EI

Start with a small embedding model or reranker that has a native reference and a measurable application outcome. Compare EI alone, the auxiliary model alone and both concurrently. Track EI time to first output, decode rate, tail latency, auxiliary throughput, output quality, peak memory and qualified energy where available. Verify actual placement. A useful result increases total completed work within an agreed EI latency and quality budget.

### NNJava export verification

NNJava supplies a model revision, preprocessing contract, input fixtures, expected outputs and acceptance criteria. A supported conversion path produces an identified artifact. DynamisNPU runs it with the same inputs. Preserve three comparisons where possible — original NNJava versus native exported model, native versus Java invocation, and repeatability across fresh sessions. Each isolates a different source of error. Training and automatic differentiation stay in NNJava.

### Hybrid prefill and decode

ANE prefill followed by Metal decode remains a separate experiment. In the investigated Gemma packages, the ANE graph exposed grouped FP16 cache slices while the Metal decoder expected separately quantized INT8 tensors. A shared address cannot reconcile those representations.

Before attempting a live handoff, prove the correspondence of layers, KV producers, heads, layout, precision, scales, positions, masks and synchronization. Distinguish the last prompt token, last physical prefill write and last committed cache entry. Verify the first generated token and continuation against a same-history control. Include conversion and synchronization in end-to-end cost. Keep EI’s independent KV compression research separate.

## 9. Evidence needed to advance

| Decision | Minimum evidence |
|---|---|
| Java bridge is viable | A clean JDK 25 consumer inspects and runs one supported model, matches native reference outputs and handles bad shapes, missing backends and repeated close safely. |
| Neural acceleration is demonstrated | A CPU control and an ANE-targeted run have documented policy and independently attributable execution evidence. Otherwise record bridge feasibility only. |
| A consumer can adopt it | The consumer’s own quality, performance, fallback, isolation and rollback criteria pass on its exact artifact and host. |
| An efficiency claim is publishable | A prospectively frozen protocol passes full rehearsal, including the actual analyzer, clock coverage, required permissions and unattended execution. Report energy separately from latency and answer quality. |

The first proof can succeed even if hardware placement remains unresolved. Defer cross-device buffer sharing, opaque state transfer, older-system Core ML support, native-image distribution and other NPU vendors until a concrete consumer and a testable backend justify them.

## 10. Proposed decisions for review

1. Establish DynamisNPU as a standalone JDK 25 inference runtime with Apple Core AI as its first provider.
2. Require explicit fallback policy, resource lifetime rules and execution evidence from the first prototype.
3. Qualify a small standalone model before committing EI or NNJava to a dependency.
4. Evaluate an independent auxiliary workload before funding a shared-state hybrid decoder.

This concept proposes responsibilities and proof criteria. Detailed APIs, packaging, implementation phases and release thresholds belong in the subsequent architecture and roadmap.

## References and provenance

- [Apple Core AI framework](https://developer.apple.com/documentation/coreai/) — model preparation, specialization and execution.
- [Apple compute unit kinds](https://developer.apple.com/documentation/coreai/computeunitkind) and [preferred compute unit](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind) — platform support, targeting and fallback.
- [Apple Core AI overview](https://developer.apple.com/core-ai/) — memory, stateful execution and model tooling.
- [JDK 25 Foreign Function and Memory API](https://docs.oracle.com/en/java/javase/25/core/foreign-function-and-memory-api.html) — calling native libraries and managing foreign memory.
- **ANE-1 morning energy export**, 24 December 2026. Archive SHA-256 `d2539a3e79143c63255de9fbb4a3c572035c931b0d957363d9e3f499d5f40b4f`. Timing medians use the exported request records. The exploratory ratio uses the median of five paired geometric block ratios. Formal research report pending at revision 0.1.
- **ANE-3 and ANE-3E architectural investigations**, December 2026. Package-specific cache compatibility observations only. No general claim of hardware interoperability.

External documentation reviewed 24 December 2026. Platform behavior and supported SDK combinations must be rechecked against the implementation host.
