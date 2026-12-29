# DynamisNPU architecture

| Document | Value |
|---|---|
| Revision | 0.1 · 24 December 2026 · Proposed for review |
| Baseline | [Approved concept, revision 0.1](../concept/DynamisNPU-Concept.md) |
| Delivery plan | [Phased roadmap](../roadmap/DynamisNPU-Roadmap.md) |
| Initial platform | JDK 25 · Apple Silicon · macOS 27 or later · Apple Core AI |
| First qualification machine | M4 Max · 128 GB unified memory |

> **Status note, 29 December 2026.** The proposed design below is unchanged. Evidence gathered since revision 0.1 settles several §10 open decisions for 0.1.0:
> - **Fixtures and platform.** `tiny-mlp-v1` ships with the source. Release qualification covered it and the FP16 SwiGLU fixture, on macOS 27 with the 27.2 SDK.
> - **Bridge.** The bridge is a Swift library behind C ABI 2, embedded in the JAR. It is ad hoc signed, its loader checks its digest, and native access is scoped to the library's module.
> - **Restrictions.** Core AI can enforce only CPU-only. Other restrictions are refused before loading.
> - **Observation.** No public observation attributes an invocation to a device. The most it gives is O-5 temporal association.
>
> 0.1.0 implements a synchronous subset of §4 and §5. The [release notes](../release/0.1.0/RELEASE-NOTES.md) describe the shipped surface. For current status and open phases, see [roadmap revision 0.2](../roadmap/DynamisNPU-Roadmap.md).

## 1. Architecture decision

DynamisNPU executes **one named function of a prepared model**. A caller chooses an artifact, a function, input tensors and an execution policy. The runtime validates the request, invokes the platform and returns the outputs with a receipt. The caller decides whether the result is acceptable for its application.

The first useful release should let a Java developer run a small, stateless model and answer four questions.

1. Which artifact and function produced these outputs?
2. Which processors could the framework use, and what evidence exists for this invocation?
3. When can the application reuse its buffers and session?
4. Did the Java path preserve the native reference result within the approved tolerance?

The initial design deliberately starts with explicit copies, synchronous Java calls and one invocation per session. These choices provide a reference against which asynchronous execution, state reuse and shared memory can be tested. Names in this document describe proposed responsibilities. They do not freeze Java signatures or Maven coordinates.

## 2. System boundary

| Owner | Accountable for | Handoff to another owner |
|---|---|---|
| **DynamisNPU** | Provider discovery, capability checks, model inspection, specialization, invocation, memory leases, session isolation and evidence | Returns typed results, completion status and a receipt. Exposes only state operations the provider can support. |
| **DynamisGPU** | GPU allocations, device identity, command encoding, queues, resource hazards and completion for commands it submits | An optional adapter imports or exports a resource only under both runtimes’ lifetime and synchronization rules. |
| **DynamisMLKernels** | Reusable mathematical kernels, precision contracts, layouts, reference cases and explicit GPU transformations | Supplies a separately qualified conversion operation when needed. Does not certify a framework compiler’s hidden arithmetic. |
| **ExpressoInference (EI)** | Model acceptance, tokenizer and chat handling, inference policy, KV semantics, sampling, speculation, cancellation, streaming and replay | Supplies an approved function, inputs and restrictions. Validates results before committing tokens or modifying reusable state. |
| **NNJava** | Training, autodiff, model definition, checkpoints, conversion semantics, golden vectors and numerical acceptance | Supplies an identified export with preprocessing, input/output meaning and tolerance. Evaluates fidelity to the original model. |

Applications may use DynamisNPU directly. Its core has no dependency on those four projects, BurrToken, LiteRT or a language-model server. The Apple provider can execute without DynamisGPU installed. When Core AI chooses GPU operations, Core AI owns those operations. DynamisGPU has no implicit control over their scheduling or completion.

## 3. Components and dependency rules

The following arrows show calls or dependencies. Dotted edges are optional. Logical boundaries need not become separate published artifacts immediately.

```mermaid
flowchart TD
  App[Standalone Java caller] --> Core[DynamisNPU Java core]
  EI[EI adapter] --> Core
  NN[NNJava adapter] --> Core
  Core --> SPI[Provider contract]
  Apple[Apple provider] --> SPI
  Apple --> FFM[JDK 25 FFM bindings]
  FFM --> Bridge[Versioned C ABI and Swift bridge]
  Bridge --> AI[Apple Core AI]
  Tools[Qualification tools] -. consume receipts .-> Core
  Interop[Optional GPU interop adapter] -.-> Core
  Interop -.-> DG[DynamisGPU]
  Interop -. explicit conversion .-> MK[DynamisMLKernels]
```

| Logical component | Principal responsibilities | Exclusions |
|---|---|---|
| Java core | Public types, policy evaluation, checked descriptors, lifecycle, error model and receipt schema | Apple classes, native library loading at class initialization, model-specific decisions |
| Provider contract | Capability discovery, inspection, preparation, invocation, status and release | Unproven vendor-independent promises. Keep internal until a second provider tests the abstraction. |
| Apple provider | Map the contract to Core AI, verify platform availability, load the matching bridge and translate diagnostics | Global changes to device policy, private frameworks, implicit model conversion |
| Native bridge | Own Swift objects, asynchronous tasks and native storage. Expose a small versioned C interface to FFM. | Java object references, Swift ABI types in Java and unbounded callbacks |
| Qualification tools | Native comparator, receipt analysis, optional trace correlation, controlled power and concurrency studies | Required privileges or sampling in the normal runtime |
| Consumer adapters | Translate domain tensors and policies, enforce application acceptance, preserve consumer receipts | Changes to general runtime behavior for one model family |

Keep native access inside the Apple binding module. Applications register or select an available provider explicitly. Probe platform compatibility before attempting to load a native binary. A caller on an unsupported host can inspect availability and choose another application path without a linkage failure on import.

## 4. Java-facing model and lifecycle

| Proposed object | Responsibility | Ownership and lifetime |
|---|---|---|
| Runtime | Provider selection, capability snapshot, resource accounting | Application-owned. Closing stops admission and drains children. |
| Model asset | Immutable identity, read-only inspection and function inventory | Caller supplies a trusted local artifact. The provider retains the needed asset lifetime. |
| Prepared model | Effective specialization policy and validated descriptors | Share across sessions only where supported. Never store caller conversation state in the shared model. |
| Function descriptor | Named inputs, outputs, states, types, dimensions and layout constraints | Immutable and bound to the prepared model. A preliminary asset summary can be incomplete. |
| Session | Per-caller execution context, ordering and any mutable state | Single owner by default. One in-flight submission. Explicit reset or replacement between trust scopes. |
| Tensor view | Storage extent, element type, shape, strides, access mode and lifetime | Borrowed inputs in the synchronous copy API. Later import paths require explicit leases. |
| Invocation | Unique identifier, progress, cancellation request and terminal completion | Internal in the synchronous path. Public asynchronous handle only after its lifetime contract passes. |
| Result and receipt | Caller-owned copied outputs and immutable execution facts | Copied outputs survive session closure. Future borrowed outputs require a closable lease and separate type. |

### Normal execution

1. Discover the provider and request a capability snapshot. Distinguish missing OS support, unavailable hardware, missing bridge and ABI mismatch.
2. Inspect a trusted model asset. Select a named function. Bind its identity and requested policy before preparation. Reject known incompatibilities early.
3. Specialize or load a prepared artifact. Validate the effective allowed targets and final function descriptor. Fail before inference if a hard restriction cannot be enforced.
4. Open a session. Validate every named binding, allocation budget, type, shape, access mode and non-aliasing rule. An invalid request must not mutate state.
5. Acquire storage leases, copy inputs to owned storage, invoke, await native completion and validate output descriptors. Copy results to caller-owned storage.
6. Return outputs and receipt. On failure return structured failure evidence without usable partial outputs. Release only after outstanding use is confirmed complete.

### Completion, cancellation and close

```mermaid
stateDiagram-v2
  [*] --> Ready
  Ready --> Running: Validated submission
  Running --> Ready: Completed and state valid
  Running --> Draining: Cancel, deadline or close
  Running --> Faulted: Completion with uncertain state
  Draining --> Ready: Quiescent and safe to reuse
  Draining --> Faulted: Quiescent with uncertain state
  Draining --> Closed: Quiescent and close requested
  Ready --> Closed: Close
  Faulted --> Closed: Release
  Closed --> [*]
```

A caller timeout changes the caller’s willingness to wait. It does not prove a native task stopped. A cancellation request can be accepted even when a running platform operation cannot be interrupted. The runtime must keep resources alive, suppress late results and refuse new work on that session until completion is known. If quiescence cannot be established, quarantine the affected session and buffers and report the outstanding work. Never return them to a pool based on a timer.

Close is idempotent. Close while busy stops new admission, requests cancellation where supported and follows the drain policy. A bounded wait can report incomplete shutdown. A successful close guarantees that the closed resource is no longer in use. Release children before parents. Finalization is not the primary lifetime mechanism.

## 5. Apple provider and native bridge

Core AI exposes model assets, specialized models, function descriptors, multidimensional arrays, mutable state views and compute streams. The provider maps only the tested subset. The initial input is a locally trusted Core AI asset with a fixed signature. A GGUF file or a LiteRT-LM package requires its own supported loading or conversion route. Keep any future Core ML provider distinct from Core AI and qualify it separately.

### ABI contract

- Begin with version and capability negotiation. Require compatible major versions, known structure sizes and explicit feature bits. Reject unsupported combinations before allocating model resources.
- Use fixed-width scalars, explicit lengths, bounded UTF-8 strings, opaque typed handles and defined ownership for every return value. Reject stale handles, handle-type mismatches and use after close. No Swift object layout crosses the ABI.
- Define operation families for discovery, inspection, preparation, session management, tensor binding, submission, wait/status, result access and release. Delay native-to-Java callbacks until independently justified.
- Contain recoverable Swift errors within the bridge. Translate them to stable error categories and sanitized provider detail. A native process crash cannot be recovered by a Java exception. Isolate destructive qualification tests in separate processes.
- The initial Java operation may block while Swift work runs asynchronously. The design must allow the Swift executor to progress without waiting on the blocked calling thread. Never retain temporary FFM arguments beyond their lease. Exercise this explicitly under repeated and concurrent calls.
- Verify the packaged bridge’s architecture, version, provenance and loading location. Document JDK 25 native access for the smallest applicable module. No privileged command or energy sampler is a runtime dependency.

### Error categories

| Category | Examples | Caller action |
|---|---|---|
| Unavailable | Unsupported OS, provider absent, wrong ABI | Choose another approved application route or stop. |
| Incompatible | Unknown function, unsupported dtype, missing capability | Correct the artifact or input. Do not guess. |
| Policy refused | Required exclusion or placement guarantee cannot be enforced | Reject before submission. Relaxation requires a new explicit request. |
| Resource unavailable | Capacity, allocation or busy-session failure | Apply caller backpressure or retry after confirmed release. |
| Execution failed | Specialization failure, backend exception, invalid output | Report phase, request identity and state disposition. Avoid automatic retry of a stateful invocation. |
| Cancelled or timed out | Caller withdrew, deadline expired | Distinguish cancellation request from native completion. |
| Evidence unavailable | Required observation missing or ambiguous | Preserve unknown status. Reject acceptance if the caller requires that evidence. |

## 6. Tensor and memory contract

The initial profile accepts fixed positive dimensions, explicit primitive element types, dense contiguous layouts and distinct inputs and outputs. Select the smallest supported profile in N0. Reject unsupported dtypes, ambiguous layouts, unexpected aliases and unbounded dimensions until separately qualified.

Each binding identifies function slot, dtype, byte order, rank, dimensions, **byte** strides, byte offset, accessible storage length, alignment, read/write mode, owner and validity interval. Convert platform element strides to byte strides exactly once. Check arithmetic for overflow before allocation or native calls. For a nonempty positive-stride view, the exclusive last byte is the offset plus the element width plus the sum of each (dimension minus one) times its byte stride. Reject an extent beyond the accessible range.

| Path | Contract and evidence |
|---|---|
| Explicit copy | Portable reference. Count bytes and conversions in both directions. Validate outputs before exposing them. |
| Borrowed host storage | Future opt-in. Prove alignment, lifetime, immutability while in flight, valid thread access and safe completion. |
| Shared GPU storage | Future adapter. Require compatible allocation, producer completion, consumer visibility, layout and a safe release signal. |
| Backend-internal storage | Report as opaque where unobservable. Never infer absence of internal copies from unified memory. |

A confined Java arena belongs to its owner thread. A shared arena permits cross-thread access but does not prevent premature close. The bridge must own a copy or retain an enforceable lease through confirmed completion. Do not retain caller memory after returning from the initial copy API. For a timed-out operation, retain only runtime-owned storage until it drains.

Track model residency, session state, input and output staging and temporary workspaces separately where measurable. Report logical tensor bytes separately from allocator or process measurements. An unknown framework allocation remains unknown.

## 7. Execution policy, placement and receipts

A **preference** can tolerate another target. A **restriction** is a condition of submission. An **evidence requirement** determines whether the caller may accept a result or make a claim. Keep all three independent.

| Example request | Required behavior |
|---|---|
| Framework default | Allow documented platform selection and record the effective policy. |
| Prefer Neural Engine | Request it when available. Report known fallback and unknown placement. Never promise exclusivity. |
| CPU-only control | Use a documented CPU-only specialization. Record the restriction and any direct observation separately. |
| No GPU work for this model | Admit only if the provider can enforce exclusion for the requested function. An ANE preference alone is insufficient. A CPU-only alternative requires caller acceptance. |
| Require exclusive ANE execution | Reject if enforcement is unavailable. A successful earlier trace cannot guarantee a later invocation. |

Apple documents fallback under preferred compute-unit specialization. Do not assume an arbitrary allowed-set setter or an ANE-only facility. Verify the installed SDK’s actual options. If an availability or placement restriction is checked at preparation, bind it to the prepared model and revalidate at session admission. A restriction on model execution does not guarantee an idle system GPU.

### Receipt schema

| Field group | Minimum information |
|---|---|
| Identity | Schema version, invocation and session correlation IDs, provider and bridge versions, OS build, device class, artifact digest, function and preparation-key identity |
| Policy | Requested preference, restrictions, enforceability, effective allowed targets, rejection reason and explicitly authorized fallback |
| Evidence | Available, planned and observed processors as separate fields, evidence source, time interval, scope, confidence limitations and unknowns |
| Data movement | Shape and dtype descriptors, known copies and conversion bytes by boundary, staging and opaque internal movement |
| Timing | Monotonic clock source and units, preparation, queue, execution boundaries, result copy and end-to-end latency when available |
| Outcome | Success or error, cancellation requested, native quiescence, output validity, state disposition and cleanup outcome |

Do not encode unknown as false, zero or an empty successful observation. “No fallback observed” differs from “fallback ruled out.” Keep receipts free of raw prompts, activations, tensor values, credentials and machine-specific paths by default. Consumer receipts can reference the invocation ID and add domain-specific evidence. A diagnostics sidecar can correlate traces after execution without rewriting the original receipt.

## 8. Preparation, state and numerical contracts

**Preparation identity.** Bind a prepared instance to immutable artifact contents, selected function or function set, provider and ABI versions, relevant OS/device compatibility, specialization options and applicable shape/precision policy. For bundles, define a canonical content manifest before deriving an identity. An application cache key cannot force or prove a platform cache hit. Record application reuse, platform-reported reuse and unknown platform behavior separately. Invalidate incompatible entries, preserve in-use resources and test cold, warm and reopened paths.

**Session state.** Mutable model state belongs to one session. Record the state schema, initialization, update and reset semantics. Opaque provider state stays opaque. Export, import, cloning and rollback are separate capabilities. A failure after possible mutation forces disposal unless a verified reset restores a known initial state. A model with no reversible state cannot support speculative rollback through that stateful route.

**Numerical qualification.** Freeze inputs, preprocessing, identities, reference dtype, absolute and relative tolerances, handling of nonfinite values and task-level criteria before running a comparison. Establish three distinct facts.

| Comparison | Question answered |
|---|---|
| Native Swift versus Java, same artifact, settings and inputs | Did the bridge preserve function semantics and tensor data? |
| NNJava source versus native exported model | What drift arose during conversion, precision changes and platform execution? |
| Repeated Java sessions, resets and failures | Is state independent and repeatability adequate for the declared consumer mode? |

EI retains contract v2, existing numerical modes and frozen captures. A candidate outside an exact contract needs a named opt-in policy and separate evidence. No accelerated route may silently downgrade an exact request.

## 9. Consumer integration decisions

### EI and an independent auxiliary model

Use a small embedding model or reranker first. Compare EI alone, the auxiliary model alone and the combined workload. Preserve the same EI build, prompt IDs, sampler and context. Report main-model latency, tail behavior, auxiliary throughput, output quality, memory and available placement evidence. A consumer may benefit even if the NPU is slower in isolation. Require measured improvement against a declared latency and quality budget before introducing automatic routing.

### NNJava and model export

NNJava defines preprocessing, test vectors, conversion provenance and output interpretation. A separately supported exporter produces the provider asset. DynamisNPU executes that asset. Preserve separate export and bridge errors so that a conversion defect is not mistaken for a Java binding defect. Training, gradients and optimizer state remain in NNJava.

### Optional GPU interoperability and hybrid inference

Start with a copied reference. A shared handoff requires a signed-off layout description, synchronization in both directions, lifetime ownership and evidence at each claimed zero-copy boundary. Keep interoperability outside both runtime cores. DynamisMLKernels may supply an explicit conversion that is measured and versioned independently.

The earlier Gemma study found grouped FP16 cache slices on one path and separately quantized INT8 tensors on the other. Treat this as an artifact-specific warning. Before any live handoff, prove layer and producer mapping, head order, masks, absolute positions, transforms, precision and scale alignment. Distinguish the semantic end of the prompt, the final prefill write and the committed cache length. Verify first-token and continuation behavior with matched history. Include all conversion and synchronization costs. Heterogeneous KV transfer and EI’s KVC research remain optional and independent.

## 10. Operational boundaries and open decisions

The caller approves assets, licenses and trust policy. The provider checks compatibility and safe resource use. Model parsing alone cannot certify safety. Routine calls require no sampler privileges. Schedulers, host locks, credential checks and energy attribution belong in external tooling. Keep benchmark instrumentation off the default execution path.

The following decisions require evidence rather than speculative API commitments.

| Open decision | Resolve at |
|---|---|
| First redistributable fixture, exact OS/SDK pair and supported dtype | N0 |
| Swift bridge packaging, signing and module access | N1, repeated at N8 |
| Which restrictions the provider can enforce and which observations are attributable | N0 and N4 |
| Safe asynchronous completion and state reset behavior | N5 |
| Whether a shared buffer path improves on an explicit copy | N6 |
| Whether a second provider justifies a public provider interface | Separate proposal after the first release |

## Platform references

Reviewed 24 December 2026. Confirm against the installed toolchain at N0.

- [Apple Core AI](https://developer.apple.com/documentation/coreai/) and [model asset inspection](https://developer.apple.com/documentation/coreai/aimodelasset)
- [Inference functions](https://developer.apple.com/documentation/coreai/inferencefunction) and [function descriptors](https://developer.apple.com/documentation/coreai/inferencefunctiondescriptor)
- [Specialization and caching](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching), [preferred compute unit](https://developer.apple.com/documentation/coreai/specializationoptions/preferredcomputeunitkind) and [allowed compute units](https://developer.apple.com/documentation/coreai/specializationoptions/allowedcomputeunitkinds)
- [Core AI profiling](https://developer.apple.com/documentation/coreai/inspecting-debugging-and-profiling-core-ai-models)
- [JDK 25 Foreign Function and Memory API](https://docs.oracle.com/en/java/javase/25/core/foreign-function-and-memory-api.html), [Arena](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/foreign/Arena.html) and [Linker](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/java/lang/foreign/Linker.html)
