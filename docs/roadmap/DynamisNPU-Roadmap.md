# DynamisNPU phased roadmap

| Document | Value |
|---|---|
| Revision | 0.1 · 24 December 2026 · Proposed for review |
| Baseline | [Approved project concept](../concept/DynamisNPU-Concept.md) · [Proposed architecture](../architecture/DynamisNPU-Architecture.md) |
| Status | Planning only. No implementation phase has started. |
| Decision authority | Larry Mitchell, with independent architectural review |
| Initial target | JDK 25 · Apple Core AI · Apple Silicon · M4 Max 128 GB |

## 1. Delivery strategy

The first release should let a standalone Java application run a small, compatible model, compare its result with a native reference, and inspect the execution evidence. It must be possible to qualify that release without changing EI, NNJava, DynamisGPU or DynamisMLKernels.

Build the smallest useful path first. Establish a native reference, cross the Java boundary, validate tensor transport and run one stateless function. Prove placement before claiming Neural Engine execution. Develop measurement readiness alongside the runtime. Keep stateful execution, GPU interoperability and consumer adoption individually reviewable.

The approved concept governs scope. The stages below are proposed sequencing and decisions. No version number, deadline, benchmark target or hardware reservation is implied. Sizes indicate relative engineering scope, not elapsed time. S covers a focused investigation, M a bounded subsystem, L work across several boundaries or failure modes.

## 2. Phase map

| ID | Deliverable | Requires | Size | Initial disposition |
|---|---|---|---|---|
| N0 | Feasibility, prior art, native fixture and qualification plan | Concept plus approved start | M | First proposed phase |
| N1 | JDK 25 bridge, discovery and ABI lifecycle | N0 | M | Core |
| N2 | Tensor contract and explicit-copy reference | N1 | M | Core |
| N3 | End-to-end stateless Java inference | N2 | L | Core preview decision |
| N4a | Placement evidence, fallback and receipts | N3, with design from N0 | M | Required for first NPU-qualified release |
| N4b | Measurement readiness and optional energy qualification | Readiness after N0, live study after N3 and N4a | M | Separate evidence track |
| N5a | Stateful sessions, reset and prepared-model reuse | N3 and N4a | L | Optional extension |
| N5b | Asynchronous completion and cancellation | N3 and N4a, plus N5a for stateful calls | L | Optional extension |
| N6a | Independent GPU and NPU workload study | N4a and qualified GPU control | M | First system experiment |
| N6b | Explicit and shared GPU buffer interoperability | N2, N4a, N5b and a demonstrated need | L | Conditional |
| N7a | NNJava exported-model fidelity | N4a and a reproducible export | M | Independent consumer decision |
| N7b | EI auxiliary inference qualification | N4a, N6a and an approved EI baseline | M | Independent consumer decision |
| N7c | Hybrid prefill and decode feasibility | N5a, N5b, N6b and an EI-approved state contract | L | Research only |
| N8 | Packaging, independent verification and release | N0–N3, N4a and every advertised feature’s gate | M | Repeat for each distribution |

N8 is a recurring release gate. Its first execution can follow N4a. N4b is required for an efficiency claim, not for a functional release. N5–N7 become release requirements only for capabilities included in a particular distribution. None of these phases is a new prerequisite for EI Phase 5x, 5b, KVC, Phase 7 or NNJava training.

```mermaid
flowchart TD
  N0[N0 Native feasibility] --> N1[N1 FFM bridge]
  N1 --> N2[N2 Tensor transport]
  N2 --> N3[N3 Stateless invocation]
  N3 --> N4A[N4a Placement and receipts]
  N0 -. measurement design .-> N4B[N4b Measurement qualification]
  N4A --> N4B
  N4A --> N8[N8 First release decision]
  N4A --> S[N5 State and async extensions]
  N4A --> C[N6a Concurrent workloads]
  N4A --> NN[N7a NNJava fidelity]
  C --> EI[N7b EI auxiliary path]
  S --> I[N6b Buffer interop]
  I --> H[N7c Hybrid research]
```

The diagram summarizes sequencing. The table controls exact prerequisites. Consumer and research branches may proceed independently when their required evidence is available.

## 3. Common evidence rules

Each phase returns a reproducible evidence package with the exact source revision, dependencies, toolchain, artifact and fixture hashes, execution policy, expected results, observed outcomes, exclusions and unresolved questions. Record negative controls and the first divergence. Preserve the preceding accepted baseline and a rollback procedure. For phases with no code, return the decision record and source inventory.

Use four outcomes for each gate.

- **Pass** — the named claim is supported within the recorded scope.
- **Partial** — a specified subset passed. List unsupported claims and blocked dependents.
- **Blocked** — missing prerequisites prevent interpretation. Record the smallest next check.
- **Stop** — evidence argues against continuing this approach. Preserve the finding and propose alternatives for review.

Freeze fixtures, comparison procedures and numerical tolerances before scoring. Report missing evidence separately from test failures. A green build cannot substitute for device qualification. A qualified provider does not automatically qualify a consumer or a different model artifact.

## 4. Core delivery phases

### N0 — Establish a viable public route

**Question.** Can a documented Apple interface run a suitable model and expose enough evidence for a useful Java runtime?

- **N0.1** Review public Core AI, Core ML, LiteRT dispatch and relevant JVM bindings. Compare licensing, minimum OS, deployment, evidence, state and tensor access. Identify features that would require private interfaces and exclude them.
- **N0.2** Inventory the actual Mac, SDK, Swift compiler, JDK, native access and available targets. Verify supported specialization policies, including whether GPU exclusion can be guaranteed. Record unavailable capabilities.
- **N0.3** Select a small, licensed, redistributable stateless fixture with deterministic inputs, a nontrivial output and a CPU reference. Prefer a fixed-shape dense tensor function. Pin artifact, source provenance, preprocessing, input bytes, expected shape, dtype and tolerance. Use a second fixture only if the first cannot exercise the ANE.
- **N0.4** Establish the native Swift reference under a CPU-only control and a Neural Engine preference. Inspect descriptors, characterize placement observability and produce an evidence plan. If a retained Gemma package cannot load directly, preserve it as a LiteRT comparator. Keep Gemma off the critical path.

**Exit.** A reproducible native function call, approved fixture, SDK capability matrix and decision on the bridge design. If native execution fails, resolve that before N1. If execution works but placement remains unknown, N1–N3 may proceed as bridge research only.

### N1 — Establish the JDK 25 bridge

**Question.** Can a Java process safely discover and own the provider?

- **N1.1** Define the minimal versioned C ABI, platform packaging, error vocabulary, opaque handle rules and module-scoped native access.
- **N1.2** Prove discovery, asset inspection, function listing and release from a clean external JDK 25 process. Confirm actual loaded library identity.
- **N1.3** Exercise missing provider, unsupported platform, ABI mismatch, invalid asset, stale handle and repeated close. Confirm recoverable failures leave the Java process usable.

**Exit.** Repeatable discovery and teardown, explicit failure receipts and no unintended Apple dependency on the portable Java path. Test native fault containment in a separate process. Stop if ownership cannot be proven.

### N2 — Prove tensor transport

**Question.** Do the exact intended bytes reach the right binding, with safe lifetimes?

- **N2.1** Freeze supported types, byte order, shapes, stride units and allocation bounds. Qualify only the profile needed by N0 first.
- **N2.2** Round-trip distinguishable patterns across the ABI before involving model mathematics. Include asymmetric shapes, corner values, canaries and multiple named inputs to expose axis or binding swaps.
- **N2.3** Test overflow, undersized storage, wrong rank or type, alignment, illegal aliasing, closed scopes and invalid thread access. Confirm rejection before native use.
- **N2.4** Account for explicit input and output copies, storage lifetime and failure cleanup. Verify outputs remain valid after session closure.

**Exit.** Exact transport for supported representations, correct refusal for unsupported cases and no early release. No zero-copy claim.

### N3 — Run the first complete Java inference

**Question.** Can a standalone consumer run the same model as the native reference?

- **N3.1** Inspect, prepare, validate the final descriptor, bind named inputs, run, copy outputs, emit a receipt and close through the public Java surface.
- **N3.2** Compare CPU-only Java with CPU-only Swift, then the preferred-ANE paths under equivalent settings. Compare the same artifact, input bytes and precision. Report reference drift separately from transport error.
- **N3.3** Repeat across new processes and fresh sessions. Include bad function names, output mismatches, memory pressure within safe limits and a failed invocation followed by clean recovery. Verify stable resource accounting.
- **N3.4** Demonstrate a consuming Java application without EI, NNJava, DynamisGPU, model conversion tools or administrator privileges.

**Exit.** A reproducible stateless preview and native agreement within frozen criteria. Label it Java bridge feasibility until placement evidence passes N4a.

### N4a — Qualify execution evidence and fallback

**Question.** Can users distinguish successful inference from verified accelerator use?

- Capture requested preference, enforceable restrictions, effective allowed devices, available plan, observed activity, fallback and unknowns independently. Bind evidence to the correct invocation or explicitly wider scope.
- Use an attributable trace or equivalent supported observation with a CPU control. Explain the observation’s limits. Correlate identifiers and time intervals. A system-wide rail reading alone is insufficient.
- Exercise an unsupported hard restriction, missing observer, mixed or unknown placement and a deliberately mismatched trace. Prove that a no-GPU request is refused before execution if exclusion cannot be guaranteed.
- Verify receipt schema, privacy defaults and failure paths. The normal runtime must work without privileged instrumentation.

**Exit.** Report bridge correctness, policy enforcement and observed placement separately. An NPU-qualified preview requires attributable ANE participation on the named fixture. If evidence is unavailable, retain the qualified bridge result and withhold the NPU claim. Do not assert exclusive ANE execution unless specifically demonstrated.

### N4b — Establish trustworthy performance and energy evidence

This phase has a preparation track and a later hardware track. Use the final ANE-1 research report when available. Preserve its original exclusions and distinguish historical reconstruction from any new study.

**Before a scored reservation**

1. Freeze each experiment and metric, quality criterion, artifact, context, ordering, estimator, exclusions, retry policy, time budget and cleanup margin. Separate correctness, latency and instrumented energy passes.
2. Confirm the current shared cross-project CPU/GPU lock, bookings, host eligibility, power state and restoration procedure. No competing CPU, GPU or ANE benchmarks.
3. Run the real scoring analyzer on an unscored trace. Verify monotonic coverage, known transitions, interval units, idle brackets, non-overlapping rails and clock alignment. Introduce a gap, overlap, missing rail and inconsistent timestamp. Each must fail for the intended reason.
4. Under the actual unattended identity, verify sampler startup and usable output after the longest permitted wait. Test loss of credentials. No automatic administrator-policy changes. If energy is required and unavailable, the experiment is not ready.
5. Publish one readiness row per requested job showing required metrics, rehearsal, lock integration, booking, launcher readback, completion reporting and cleanup. State the total requested, armed and blocked. A partially armed set is never described as fully ready.

**During qualification** compare like-for-like native and Java calls. Separate initialization, specialization, reopening, warm execution, queue time and copies. Measure quality, throughput and latency distributions. Use the agreed interleaved protocol and independent blocks. Report signed above-idle component energy only under the frozen coverage rule. Record gross and net values, power, sampling overhead, missing runs and uncertainty. Keep exploratory estimates separate.

**Exit.** Reproducible measurements for each accepted metric. A failed energy gate withholds efficiency claims while leaving separately qualified latency and correctness evidence intact.

## 5. Optional extensions and consumer qualifications

### N5a — Stateful sessions and specialization reuse

Distinguish application-level prepared-model reuse from platform cache hits and session state. Test cold preparation, process reopen, identity changes, incompatible cache invalidation and in-use eviction. Compare fresh state, alternating independent sessions, reset and failed updates. Check that state from one session cannot affect another. Expose only proven reset, snapshot or transfer features.

**Exit.** State isolation and lifecycle evidence with a fresh-session control. If reset cannot be proven, require disposal and recreation. Never imply rollback from successful reset alone.

### N5b — Asynchronous execution and cancellation

Introduce public completion handles, bounded admission and explicit storage leases. Test cancellation before submission, during execution and after completion, plus concurrent close, caller timeout, late completion and backend failure. Confirm that a blocked caller cannot starve the Swift executor. Demonstrate bounded resource use under a stalled consumer.

**Exit.** No released buffer is reused before confirmed completion. Each invocation has one terminal disposition. Stateful asynchronous operation additionally requires N5a. Retain synchronous access as the reference and rollback path.

### N6a — Independent concurrent workloads

Use a fixed GPU workload and an independent, observable auxiliary model. Compare GPU alone, auxiliary alone, sequential execution and overlapping execution at equal useful work. Include a CPU-only auxiliary control where practical. Measure primary latency, tail behavior, completed auxiliary work, quality, actual processor mix and peak residency. Record energy only if N4b qualifies it.

**Exit.** Report benefit or contention against a predeclared primary workload budget. Separate a beneficial mixed-device result from a claim of GPU isolation. A negative result is valuable and can close this branch without blocking the runtime.

### N6b — GPU interoperability

Start from a consumer requirement and a copied baseline. Define resource provenance, format, stride, ownership, barriers, visibility and lease termination. Qualify host sharing before proposing native GPU resource sharing. Test stale reads, early reuse, incompatible layout and transfer failure. Charge conversion, synchronization and intermediate storage to the comparison.

**Exit.** Demonstrate correct data and ownership at each boundary. Claim zero-copy only where demonstrated. Keep the explicit-copy route if sharing is unavailable or demonstrates no system benefit.

### N7a — NNJava exported-model fidelity

NNJava nominates a small model and supplies the training revision, export method, preprocessing, golden vectors and task criteria. Compare NNJava with native execution of the export, then native execution with Java. Separate conversion drift, precision drift and bridge errors. Do not require a direct NNJava-to-Core-AI converter for the first proof if a documented intermediate route exists.

**Exit.** A model-specific qualification record and an NNJava-owned adoption decision. Keep training and gradients on their existing paths.

### N7b — EI auxiliary inference

Select one embedding or reranking workload before considering speculation. Freeze the EI baseline, model, tokenizer, prompt IDs, precision and workload. Compare main-task performance and output stability at matched quality under N6a conditions. Exercise contention, unsupported policy, unavailable provider, cancellation and rollback to EI alone. A production asynchronous integration also requires N5b.

**Exit.** EI decides whether to adopt the optional adapter. Preserve existing default and fast-exact behavior and applicable frozen captures. The adapter must be removable without changing EI’s baseline execution.

### N7c — Conditional hybrid prefill and decode research

Begin only when a model pair exposes a compatible or explicitly convertible state contract. Verify every producer/consumer mapping, layout, dtype, scale, visibility mask, position and committed extent. Compare a one-step continuation, then matched-history sequences, then free generation. Test partial windows, eviction and failed handoff. Count all conversion costs, repeated work and memory peaks.

**Exit.** Require a correct continuation and a measured benefit against the strongest single-path baseline before proposing integration. If the platform hides required state, record the limitation and stop. No release or KVC dependency.

## 6. N8 — Distribution and release decision

Apply this gate to each proposed feature set. A candidate is identified by Java artifacts, native bridge, model fixture, supported platform matrix and exact evidence bundle.

| Release check | Evidence required |
|---|---|
| Clean installation | External JDK 25 consumer with verified Java and native artifact identities, documented native access and no privileged runtime dependency |
| Platform support | Tested OS/SDK/architecture combinations, load and ABI failures, unsupported-host behavior, signing and distribution decisions |
| Reproducibility | Immutable source revisions, build instructions, dependency manifest, artifact checksums, differences explained and fixture rights reviewed |
| API and lifecycle | Compatibility policy, examples, cleanup tests, supported shapes and dtypes, concurrency limits and error handling |
| Claims | Named model and device evidence, fallback limitations, separate performance and energy dispositions |
| Recovery | Previous accepted artifacts or removal procedure, backward-compatible receipt reader policy and cache invalidation plan |

**Release outcomes**

- **Bridge preview** after N3, for review and testing only. Label hardware placement unresolved if appropriate.
- **First NPU-qualified distribution** after N4a and N8. Limit claims to verified stateless functions and platforms. No generic acceleration guarantee.
- **Later extensions** repeat N8 for the precise capabilities included. An energy claim requires N4b. Stateful, concurrent, interoperability and consumer claims require their own gates.

Release approval, versioning, public distribution and downstream adoption remain separate decisions for Larry. This roadmap does not authorize implementation or booking a measurement window.

## 7. First review package expected

When separately commissioned, N0 should return a concise decision paper, primary-source prior-art comparison, native fixture and license inventory, local toolchain report, provider capability matrix, golden-output provenance, trace feasibility, risks, and proposed N1 acceptance checks. The first question for review is whether the public route warrants investment in the Java bridge.
