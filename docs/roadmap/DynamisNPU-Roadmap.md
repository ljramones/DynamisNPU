# DynamisNPU phased roadmap

| Document | Value |
|---|---|
| Revision | 0.2 · 29 December 2026 · Proposed for review. Replaces revision 0.1 of 24 December 2026 |
| Baseline | [Approved project concept](../concept/DynamisNPU-Concept.md) · [Proposed architecture](../architecture/DynamisNPU-Architecture.md) |
| Released | DynamisNPU 0.1.0. Tag `v0.1.0` → `ad5823200f98fbc955374aba3dc5aade15b2f901` ([release notes](../release/0.1.0/RELEASE-NOTES.md), [platform matrix](../release/0.1.0/PLATFORM.md)) |
| Status | 0.1.0 ships a stateless Java bridge to Apple Core AI. On one fixture, research has associated Neural Engine activity with Neural Engine-preferred calls in time (O-5), but it has not attributed any call. No placement, performance or energy claim is qualified. The next priority is measurement (N4b / NCM-3). |
| Decision authority | Larry Mitchell, with independent architectural review |
| Target host | JDK 25 · Apple Core AI · Apple silicon · M4 Max 128 GB |

This roadmap authorizes nothing. It does not approve any implementation, booking, hardware experiment, provider, API, version number or release date. Each phase starts only when it is separately commissioned. Proposed numeric targets are marked *provisional*: they are not gates until they are approved before measurement.

**Reading guide.**
- What ships today: §2 and the [README](../../README.md).
- What the experiments establish: §2 and §4.
- What to fund next: §5 to §7 and the next-work table in §8.
- Results that would justify stopping a line of work: each phase's *Stop* condition.

## 1. Changes since revision 0.1

- **Delivered work is recorded.** N0 to N3, the N4a evidence contract and the first N8 distribution (0.1.0) are recorded with their outcomes, along with the developer lessons and the Neural Engine placement studies. Revision 0.1 said "No implementation phase has started".
- **N4b and NCM-3 are now one entry.** The measurement programme merges N4b (this roadmap) with NCM-3 (the Core ML comparator series) and is the first priority.
- **Three phases are new:**
  - N4c, M4 Max characterization;
  - N4d, graph optimization;
  - N7d, exploratory speculative drafting with a Neural Engine draft model.
- **N6a and NCM-4 are now one entry**, with provisional investment targets at 4K and 32K context.
- **Retained phases:** NCM-5, N7b, NCM-6, N5a, N5b, N6b, N7a and N7c, with their real dependencies.
- **ND2**, the direct (private-interface) route, is recorded as deferred, with a reopening condition.
- **Parallel development is explicit.** §8 sets out the ExpressoInference (EI) and DynamisNPU lanes, separates engineering dependencies from conflicts over the same Mac, and names the first cross-project gates.
- **Review amendments.**
  - The energy sampler is a prerequisite only for energy scoring. Latency-only work, NCM-3.1 included, does not need it.
  - NCM-3.1 has eight cells: two policies for each of two providers, each called from Java and from native Swift.
  - The scientific gate and the operational gate are stated separately, in prose, tables and the §8 diagram.

## 2. Current position, 29 December 2026

Status vocabulary:

| Status | Meaning |
|---|---|
| **Shipped** | Part of the published 0.1.0 release |
| **Demonstrated** | Shown by a delivered study within its stated scope. Not a release claim |
| **Incomplete** | Started, but did not reach its exit. Its results are kept with their limits |
| **Proposed** | Defined here. Not commissioned and not run |
| **Deferred** | Not to proceed now. A reopening condition is stated |
| **Blocked** | Cannot proceed until a named prerequisite exists |

The table has one authoritative entry per investigation. "Review" gives the review state that the evidence records. *Delivered* means a review package exists but no acceptance record was located for this revision. It is not a rejection.

| ID (legacy names) | Investigation | Status | Outcome and scope | Review |
|---|---|---|---|---|
| N0 | Public route feasibility | Demonstrated | Java → C ABI → Swift → Core AI works. The CPU control was bitwise identical to a native Swift caller (24 Dec). N1–N3 proceeded as bridge research under N0's exit rule. | No formal N0 exit record located |
| N0.4 (Formal-1, R2A, R2B, R2C) | Neural Engine-preference run and placement observability | Demonstrated | R1 numerics PASS. Placement: Formal-1 O-2 (no trace); R2A O-3; R2B-6 O-5 (335/344 calls, 4/4 preferred processes); R2C-1 O-5 replication (339/344). In R2C the first call in each process never showed Neural Engine activity. O-6 is unavailable. | Delivered |
| R2D | Native idle latency and the cost of keeping a function warm | Demonstrated (exploratory) | Native Swift caller, R2B-6 fixture, preferred policy. 6 s was the first repeatably slow idle gap. A one-row priming call saved 19.50 ms at 10.99 J per idle minute (4 paired blocks). The incremental cost of keeping the full function warm could not be established. These are hypotheses for NCM-3, not targets. | Delivered |
| N1 | JDK 25 bridge, ABI 2 lifecycle | Shipped | ABI 2 with negotiation, generation-tagged handles, call leases and policy refusal | Accepted (PASS, 25 Dec) |
| N2 | Tensor transport, explicit copies | Shipped | Strided caller memory, exact transport, refusal before native use | Accepted (PASS, 25 Dec) |
| N3 | Stateless Java inference | Shipped | Public `ModelArtifact` → `NpuModel` → `NpuSession` → `Prediction` surface | Accepted as a stateless preview for the tiny-mlp fixture (26 Dec) |
| N4a (N4a.1) | Execution evidence, fallback and receipts | Shipped (evidence contract). Placement claim withheld | Receipts, placement records and refusal of unenforceable policies ship in 0.1.0. Placement: N4a O-4 (Neural Engine activity also in idle windows); the N4a.1 replication reached O-5 and was closed at O-5. Physical placement per call is unknown. | Delivered; N4a.1 closed at O-5 |
| N4b / NCM-3 | Measurement: latency, throughput, bridge cost, energy | Incomplete (N4b); Proposed (NCM-3) | N4b (26 Dec): 1,108 diagnostic calls correct. Gates failed before scoring (load 3.20 against 3; WindowServer 26.1% against 20%). 0/4 paired latency blocks. Energy blocked (no qualified sampler). Its timings are unqualified diagnostics. | Delivered |
| N4c | M4 Max characterization | Proposed | — | — |
| N4d | Graph optimization | Proposed | — | — |
| N5a | Stateful sessions | Proposed | Out of scope for 0.1.0 | — |
| N5b | Asynchronous completion | Proposed | 0.1.0 is synchronous | — |
| N6a / NCM-4 | Concurrency with EI decode | Proposed | First cross-project gate (§8) | — |
| N6b | GPU buffer interoperability | Proposed (conditional) | Explicit copies remain the baseline | — |
| NCM-5 | Representative auxiliary workload | Proposed | — | — |
| N7a | NNJava export fidelity | Proposed (consumer decision) | — | — |
| N7b | EI auxiliary application | Proposed (consumer decision) | — | — |
| N7c | Hybrid prefill and decode | Deferred (longer term) | — | — |
| N7d | Speculative drafting with a Neural Engine draft model | Proposed. Live work blocked on EI-IRX-3 and NCM-4 | Second cross-project gate (§8) | — |
| NCM-6 | Provider adoption (Core ML) | Deferred until NCM-4 and NCM-5 evidence exists | — | — |
| N8 (N8.1–N8.3) | Distribution gate | Shipped for 0.1.0 | The first N8 review (26–27 Dec) deferred the release. N8.1–N8.3 requalified the candidate, and 0.1.0 was published on GitHub Releases (28 Dec). It is not on Maven Central. | Published; release review delivered |
| EX-1 | Developer lessons 01–09 | Demonstrated | 9/9 lessons pass on the released JAR. Examples live on `main`, not in the release artifacts | Delivered; merged |
| EX-2 | Lesson 10: MiniLM sentence embeddings | Demonstrated | Transformer correctness on the tested all-MiniLM-L6-v2 pipeline: 43 inputs within 3 × 10⁻⁷ of the reference under both CPU-only and Neural Engine preference; 10/10 rankings. Placement unknown | Delivered; merged |
| NCM-0 | Core ML provider options | Demonstrated | NCM-1 advanced conditionally. Provider adoption and EI value deferred | Delivered |
| NCM-1 | Core ML numerics on the R2B-6 and tiny-mlp fixtures | Demonstrated | PASS within frozen criteria. `MLComputePlan` reports anticipated devices, not execution | Delivered |
| NCM-2 | Core ML placement | Incomplete | Core AI O-5 (340/344). The Core ML arm was void, not negative, because of a trace-label mismatch | Delivered |
| NCM-2R | Core ML placement replication | Incomplete | 7 of 9 recordings. Core AI O-9 and Core ML O-9 (3 of 4 required processes). Coded test 3/4, not confirmed. NCM-3 readiness DEFER. Kept separate: never pooled with NCM-2R2 | Delivered |
| NCM-2R2 | Core ML placement replication, fresh blinded schedule | Demonstrated | Core AI O-5 and Core ML O-5, each 340/344 calls across 4 processes, with clean controls. Coded association replicated in 4/4 eligible blocks. NCM-3 readiness ADVANCE, to planning only | Delivered; closeout delivered for review |
| ND0–ND1 | Direct (private-interface) Neural Engine route | Demonstrated (research) | The private route compiles graphs through Apple's compiler; it does not program kernels. Placement control and performance benefit were not established. Decode-path offload was stopped. Distribution was stopped pending legal review. | Delivered |
| ND2 | Direct-route numerical prototype | Deferred | Reopen only against a specific measured limitation of the public frameworks (§7) | — |

**What the placement evidence does and does not say.**
- O-5 means that Neural Engine activity overlapped preferred calls in time, while CPU-only arms, controls and idle windows stayed clean.
- O-5 is consistent with Neural Engine participation.
- O-5 does not attribute any call, prove exclusive placement, give a placement percentage or carry over to later invocations, other models or other hosts.
- No speed or energy claim follows from O-5.
- Each O-5 study missed a few calls. Where the misses were diagnosed, they were mostly the first call in a process. The four misses per provider in NCM-2R2 were not diagnosed.
- The NCM-2R2 coded test reached the floor of its permutation test (p = 8.3 × 10⁻⁵ with 12,000 draws). Its significance therefore cannot be resolved further.

## 3. Common evidence rules

Each phase returns a reproducible evidence package. It records the exact source revision, dependencies, toolchain, artifact and fixture hashes, execution policy, expected results, observed outcomes, exclusions and unresolved questions. Record negative controls and the first divergence. Preserve the preceding accepted baseline and a rollback procedure. For phases with no code, return the decision record and source inventory.

Each gate ends with one of four outcomes:

- **Pass:** the named claim is supported within the recorded scope.
- **Partial:** a specified subset passed. List the unsupported claims and the blocked dependents.
- **Blocked:** missing prerequisites prevent interpretation. Record the smallest next check.
- **Stop:** the evidence argues against continuing this approach. Preserve the finding and propose alternatives for review.

Freeze fixtures, comparison procedures and numerical tolerances before scoring. Report missing evidence separately from test failures. A green build cannot substitute for device qualification. A qualified provider does not automatically qualify a consumer or a different model artifact.

**Four claim levels stay distinct.**

| Level | Source | In 0.1.0 |
|---|---|---|
| Request | The caller's `ComputePolicy` | Recorded in every receipt |
| Framework plan | What the framework reports it intends | Core AI exposes no plan, so planned placement is `unknown`. Core ML's `MLComputePlan` reports anticipated devices, not execution |
| Receipt | The library's record of one prediction: identity, policy, status, copies, timings, unknowns (`dynamisnpu.prediction/2`) | Shipped; placement fields are `unknown` |
| Independent observation | An external trace or counter, outside the library | Research studies only, graded on the scale below |

**Placement observation scale.** O-1 to O-8 are defined in the N0.4 run sheet; NCM-2R added O-9.

| Grade | Meaning |
|---|---|
| O-1 | A preferred call or process failed. Numerical failure; stop |
| O-2 | No usable boundary, such as no trace. Placement unobservable in that configuration |
| O-3 | The trace works, but shows no Neural Engine activity in preferred windows. Trace sensitivity not established |
| O-4 | Neural Engine activity also appears in controls or idle windows. Ambiguous |
| O-5 | Overlap only in preferred windows, meeting the frozen criteria. Temporal association, not attribution |
| O-6 | A direct link from activity to the invocation. Not available through any public route examined |
| O-7 | GPU activity in preferred windows. Reported alongside O-3 to O-6 |
| O-8 | Invalid window. No result |
| O-9 | Incomplete. Every usable process hit, but fewer processes than the frozen rule requires |

**Measurement admission.**
- Timed or energy work starts only when admission to the host is reliable, display and idle controls pass, and, for energy, a validated sampler is ready.
- Exclusion must hold for the whole timed interval. A check made only before the run is not enough.
- Results gathered while admission failed are unqualified diagnostics. Keep them, but never use them as scored results.

## 4. Completed delivery phases

The questions and exit gates below are kept from revision 0.1. Each phase adds a recorded outcome.

### N0 — Establish a viable public route

**Question.** Can a documented Apple interface run a suitable model and expose enough evidence for a useful Java runtime?

**Plan (0.1).** N0.1 prior-art review, N0.2 inventory of the host and SDK, N0.3 fixture selection and N0.4 native reference under CPU-only and Neural Engine preference.

**Exit (0.1).** A reproducible native function call, an approved fixture, an SDK capability matrix and a decision on the bridge design. If execution works but placement remains unknown, N1–N3 may proceed as bridge research only.

**Outcome.**
- The CPU control arm passed on 24 December.
- N0.4 ran the Neural Engine arm natively: R1 PASS, and placement evidence grew from O-2 to O-5 on the FP16 SwiGLU fixture R2B-6.
- The only restriction Core AI can enforce is CPU-only.
- N1–N3 then proceeded under the bridge-research rule. No separate formal N0 exit record was located.
- See the historical [N0 status](../n0/N0-STATUS.md).

### N1 — Establish the JDK 25 bridge

**Question.** Can a Java process safely discover and own the provider?

**Exit (0.1).** Repeatable discovery and teardown, explicit failure receipts and no unintended Apple dependency on the portable Java path. Test native fault containment in a separate process.

**Outcome.**
- PASS (25 December).
- C ABI 2 adds:
  - a status on every call;
  - negotiation before binding;
  - generation-tagged handles and call leases;
  - refusal of `EXCLUDE_GPU` and `REQUIRE_NEURAL_ENGINE` before any Core AI call;
  - a check of the library's identity.
- See the [ABI 2 notes](../n1/N1-Bridge-ABI-2-Notes.md).

### N2 — Prove tensor transport

**Question.** Do the exact intended bytes reach the right binding, with safe lifetimes?

**Exit (0.1).** Exact transport for supported representations, correct refusal for unsupported cases and no early release. No zero-copy claim.

**Outcome.** PASS (25 December). See the [N2 decision](../n2/N2-Decision.md) and the [transport contract](../n2/N2-Tensor-Transport-Contract.md). Explicit copies remain the correctness baseline for every later phase.

### N3 — Run the first complete Java inference

**Question.** Can a standalone consumer run the same model as the native reference?

**Exit (0.1).** A reproducible stateless preview and native agreement within frozen criteria. Label it Java bridge feasibility until placement evidence passes N4a.

**Outcome.** Larry accepted the stateless preview for the tiny-mlp fixture on 26 December, after an independent PASS ([acceptance record](../n4a/accepted-n3.md)). Physical placement remained unknown.

### N4a — Qualify execution evidence and fallback

**Question.** Can users distinguish successful inference from verified accelerator use?

**Exit (0.1).**
- Report bridge correctness, policy enforcement and observed placement separately.
- An NPU-qualified preview requires attributable Neural Engine participation on the named fixture.
- If that evidence is unavailable, retain the qualified bridge result and withhold the NPU claim.

**Outcome.**
- 0.1.0 ships the evidence contract: receipts, placement records with explicit unknowns, and refusal of unenforceable restrictions before loading. See the [N4a contract](../n4a/contract.md).
- Attributable participation was not achieved. N4a was O-4, and the N4a.1 replication was O-5, temporal association only, and was closed at that level.
- The NPU claim is withheld, as the exit rule requires.

### N8 — First distribution (0.1.0)

The first N8 review, on 26–27 December, deferred the release decision. N8.1 to N8.3 requalified the frozen candidate: a clean install, an artifact review and a record of matched identities. 0.1.0 was published on GitHub Releases on 28 December, with the claims limited as §9 requires. The N8 gate itself is unchanged (§9).

## 5. Track A — Measure the accessible execution stack

Track A measures what the public routes cost and deliver before anything is optimized or integrated.

### N4b / NCM-3 — Measurement programme (first priority)

**Legacy names.** N4b, from roadmap revision 0.1, and NCM-3, matched latency and energy, from the Core ML series. They are now one programme.

**Status.**
- N4b is Incomplete. Its 26 December diagnostics are unqualified because the gates failed before any scored work: they must not stand in for scored latency.
- NCM-3 is Proposed. NCM-2R2 supports ADVANCE to planning only.
- NCM-2R is recorded separately as Incomplete. Its results are never pooled with NCM-2R2.

**Question.** On the M4 Max, compared with enforced CPU-only execution of the same artifact, what does each public route deliver and cost? The routes are the Core AI Neural Engine preference and, as a comparator, Core ML `cpuAndNeuralEngine`.

**Workloads.**
- **Anchor: R2B-6 FP16 SwiGLU** (1×128×512 → 1536 → 512). It is O-5 on both providers, and its tolerance is frozen (atol 0.17, RMS ≤ 0.019).
- **Representative: MiniLM**, the all-MiniLM-L6-v2 encoder of lesson 10. It has a fixed 128 tokens and float32. Its EX-2 criteria are frozen: |Δ| ≤ 10⁻⁴ against the reference, and rankings equal. Its placement is **not established**. It needs its own placement check, graded on the O scale, before any result that depends on placement is interpreted.

**Baseline.** Core AI with `CPU_ONLY` on the same artifact and inputs. A native Swift caller is the baseline for bridge cost.

**Variants.**
- **Providers and policies.** Core AI `CPU_ONLY`; Core AI `PREFER_NEURAL_ENGINE`; Core ML `cpuOnly` and `cpuAndNeuralEngine`.
  - Core ML stays a comparator: it is not a DynamisNPU provider.
  - Its `cpuAndNeuralEngine` policy excludes the GPU but permits the CPU.
- **Callers.** Java through DynamisNPU, and the native Swift caller.
- **Operating modes.**
  - Idle: no work, measured for baseline power.
  - On demand: a request arrives after an idle gap, so the measurement includes reactivation.
  - Primed: the function is kept warm by a maintenance call. R2D's priming results are hypotheses to retest, not targets.
- **Lifecycle.** Cold preparation (first specialization), cached preparation, reactivation after predeclared idle gaps, the warmed steady state, and sustained operation over minutes.

**Metrics.**
- Equivalence to the frozen reference.
- Preparation time, cold and cached.
- Latency of the first call and of reactivation, as a function of the idle gap.
- Warm latency distribution: median, p95 and p99.
- Throughput.
- Bridge cost, Java minus native, with copies reported separately.
- Process memory and residency, and CPU time.
- Drift under sustained load.
- Energy: signed above-idle energy under a frozen coverage rule, per useful request and per idle minute.
- A paired comparison of the providers.

**Correctness.** Every arm must meet its workload's frozen criterion. A failing arm is reported as a failure, never as a slow result. Correctness and placement stay separate: a passing tolerance says nothing about where a call ran.

**Dependencies.**
- *Engineering:*
  - a frozen measurement plan and analyzer;
  - for energy scoring only, an energy sampler qualified under the identity that actually runs it. Qualify it attended first; any later unattended identity needs its own qualification. Latency-only work, NCM-3.1 included, has no sampler prerequisite;
  - admission tooling that holds exclusion for the whole timed interval;
  - a host run supervisor accepted for live use, including its cancellation and timeout handling and a finalization reserve shown to be sufficient;
  - display and idle controls.
- *Host time:* exclusive windows on the shared Mac.
- None of these is an EI dependency.

**Before scoring.** The N4b preparation checklist is retained:
- frozen metrics and estimators;
- a rehearsed analyzer, including its failure cases;
- for energy scoring only, the sampler qualified under the identity that runs it (attended first; an unattended identity separately);
- one readiness row per job.

The 26 December gate failures show that the idle gate must pass in practice, not only on paper.

**Gates for NCM-3.1.** The two gates are separate. Passing one says nothing about the other.

| Gate | Holds today | Requires |
|---|---|---|
| Scientific | Yes, for planning only | NCM-2R2's ADVANCE to planning on the anchor (O-5, 340 of 344 calls associated per provider), the frozen fixture and tolerance, and a reviewed plan frozen before any scoring |
| Operational | No | A reviewed plan; a run supervisor qualified for live use and authorized; a validated cleanup budget; continuous exclusion for the whole timed interval; idle and display controls that pass in practice; fresh admission; and Larry's separate authorization of each live run |

Planning may proceed today. Live scoring waits for both gates.
- Stand-in qualification of the run supervisor does not qualify it for live use.
- Periodic admission checks detect interference, but they cannot by themselves establish continuous mutual exclusion.

**Advance, defer, stop.**
- **Advance to N4c, N4d and NCM-4 planning** when the anchor's latency is scored on complete paired blocks under the frozen precision rule, with correctness passing in every arm.
- **Defer energy claims** if the sampler fails qualification. Latency and correctness remain valid on their own.
- **Stop the Core ML comparator arm** if it fails numerics, or if its placement fails to replicate under NCM-3 conditions.
- **Stop or redirect the programme** if no public route shows a reproducible difference from CPU-only beyond the predeclared uncertainty. Record that negative result.

**Expected decision.**
- Whether either public route has a measurable, reproducible latency or energy profile that differs from CPU-only for the anchor and for MiniLM.
- Whether priming policy matters.
- Whether the Core ML comparator warrants further work, which feeds NCM-6.

**Minimal first experiment (NCM-3.1).**
- Latency only, on the anchor only. There is no energy measurement, so there is no sampler prerequisite.
- **Eight cells.** Core AI `CPU_ONLY` and `PREFER_NEURAL_ENGINE`, and Core ML `cpuOnly` and `cpuAndNeuralEngine`. Each is called from Java and from a native Swift caller.
- **Contrasts.**
  - Primary: each provider's preferred policy against its own CPU-only control. The control uses the same provider, artifact and caller.
  - Secondary: bridge cost and comparisons between providers.
- **Java comparator bridge.** The Java cells for Core ML need a research-only bridge: Java calling a small native shim that calls Core ML.
  - It does not exist yet.
  - It is not a DynamisNPU provider and implies no shipped Core ML support.
  - If it proves infeasible, those two cells are reported as not run.
- **Placement.** A CPU-permitted preference (`PREFER_NEURAL_ENGINE`, `cpuAndNeuralEngine`) is never read as guaranteed Neural Engine execution. Placement evidence stays separate from timing.
- **Measurements.** The warmed steady state, plus reactivation at a small predeclared set of idle gaps.
- **Design.** Complete paired blocks under the frozen four-block precision rule.

**Separately scoped extensions.**
1. MiniLM: a placement check, then latency.
2. Energy, after the sampler qualifies.
3. Cold preparation and the specialization cache.
4. Sustained and thermal behaviour.
5. Memory and CPU profiles.

### N4c — M4 Max characterization

**Status.** Proposed. It reuses the NCM-3 harness and measurements.

**Question.** How do public-route latency and throughput change with each of the following on this M4 Max?
- dispatch pattern;
- matrix dimensions;
- sequence and batch shape;
- graph depth;
- working-set size.

What can the public frameworks let us infer about the behaviour underneath?

**Baseline.** The NCM-3 anchor, with a CPU-only arm at every point.

**Variants.**
- *Initial bounded sweep:*
  - dispatch: back-to-back against paced calls, plus a minimal graph to isolate per-call overhead;
  - matrix dimensions around the anchor;
  - row count (sequence or batch);
  - depth, as chained identical blocks;
  - total weight bytes.
- *Later, scoped separately:*
  - layouts;
  - precision;
  - quantization that the public tools support;
  - switching between models;
  - reactivation;
  - sustained load;
  - energy.

**Metrics.**
- Preparation, bridge, copy and end-to-end costs, each reported separately.
- Per-call latency (median and p95) and throughput.
- The placement grade for each shape: a shape can fall back to the CPU or GPU, and must be checked rather than assumed.

**Correctness.** Each generated graph has a CPU reference and a tolerance frozen before scoring. Record failures, never drop them.

**Interpretation rules.**
- Published hardware figures, such as Apple's TOPS for M4, are hypotheses: no measurement here is calibrated against them.
- A discontinuity in latency alone cannot establish physical cache capacity or on-chip structure.
- Public frameworks allow inference from:
  - timing;
  - temporal trace association;
  - Core ML's anticipated-device plan.
- They do not reveal:
  - the device used by an operation;
  - on-chip memory;
  - scheduling.

**Dependencies.** The NCM-3 harness and admission. An isolated authoring environment, approved separately, for generating graphs; authoring tools stay outside the runtime.

**Advance, defer, stop.**
- **Advance to the later variants** when the initial sweep reproduces across independent blocks.
- **Treat a shape graded O-3 as a CPU or GPU result** and report it that way. Stop that dimension's Neural Engine interpretation.
- **Defer energy** until NCM-3 qualifies the sampler.

**Expected decision.** Which shapes and working sets merit N4d transformations and NCM-4 or NCM-5 workloads. The output is a characterization note, not a product claim.

**Minimal first experiment.**
- The anchor's SwiGLU at a few predeclared row counts, plus a minimal graph.
- Core AI preference against CPU-only.
- Warm latency only, reusing the NCM-3 controls.
- The points are to be frozen at plan review.

### N4d — Graph optimization

**Status.** Proposed.

**Question.** Which semantics-preserving graph transformations of a qualified model change public-route performance or placement, and at what cost in conversion and numerics?

**Baseline.** A qualified, unchanged graph (the anchor, then MiniLM) with its NCM-3 measurements.

**Variants.** One transformation at a time:
- FP16 specialization;
- layout;
- linear against an equivalent 1×1 convolution;
- fixed shapes;
- operator fusion;
- partitioning into separate functions.

Combinations are tested only after isolated gains reproduce.

**Metrics.** For each variant, all of the following:
- placement, rechecked on the O scale;
- numerical error against the reference and against the unchanged graph;
- retrieval rankings for MiniLM (top-1, top-3, MRR);
- conversion time and tool versions;
- the NCM-3 performance metrics.

**Correctness.** The unchanged graph's frozen criteria apply. A precision-changing variant needs its own tolerance, approved before scoring. MiniLM in FP16 has no approved tolerance yet.

**Dependencies.**
- An NCM-3 baseline for the same graph.
- An isolated authoring environment.
- N4c results, to choose which transformation to try first.

Optional authoring tools stay separate from the runtime: no converter enters the DynamisNPU runtime artifact.

**Advance, defer, stop.**
- **Drop** a transformation that breaks tolerance or rankings.
- **Stop the phase** if no single transformation gives a reproducible gain over the unchanged graph.
- **Defer automation**, such as a rewrite tool, until benefits repeat across more than one model.

**Expected decision.** A short list of qualified transformations per model, and whether automation is warranted.

**Minimal first experiment.** On the anchor, replace the linear layers with equivalent 1×1 convolutions: same precision, fixed shape. Measure numerics, placement and warm latency against the unchanged graph.

## 6. Track B — Demonstrate useful concurrency

### N6a / NCM-4 — Concurrency with EI decode

**Status.** Proposed. It is the first cross-project gate (§8).

**Question.** Can an auxiliary model on a public route run concurrently with EI's Metal decode and deliver useful net work, within a budget declared before measurement?

**Baseline.** Four conditions, compared over matched request mixes:
- EI decode alone, at 4K and at 32K context;
- the auxiliary model alone;
- sequential alternatives;
- the auxiliary model on CPU only.

**Variants.**
- *First:* EI decode plus MiniLM, under the Core AI preference and under CPU-only. The anchor SwiGLU serves as a controlled stressor.
- *Later, only when justified:* prefill and reranking.

**Metrics.**
- Decode rate.
- p95 and p99 inter-token latency.
- Auxiliary throughput.
- Memory pressure, swap, CPU, energy and thermals.

Correctness evidence and placement evidence stay separate.

**Provisional investment targets.** These are for review before measurement and are not adopted gates. Each is measured against EI alone and the auxiliary model alone, at both 4K and 32K:
- at most 5% loss of decode rate;
- at most a 5% increase in p95 inter-token latency;
- at most a 10% increase in p99 inter-token latency;
- at least 80% of isolated auxiliary throughput;
- no attributable growth in swap.

**Correctness.** EI's results must be exact under EI's own contract, and the auxiliary model must stay within its qualified tolerance.

Before execution, define:
- matched denominators;
- the EI-approved frozen baselines at both depths;
- the treatment of uncertainty;
- the rule for an inconclusive result.

As of 29 December, EI reports that no frozen decode-throughput baseline has been adopted: its frozen 4K and 32K evidence consists of exactness references (logits captures), not throughput baselines. Baseline ownership and the provisional targets are still to be agreed with EI's owners.

**Dependencies.**
- *Engineering:*
  - NCM-3.1, the anchor measurements and harness;
  - the MiniLM numerics from EX-2 and the MiniLM placement check from NCM-3;
  - an EI-approved, frozen decode baseline at 4K and 32K;
  - admission for long concurrent runs.
- *Host time:* an exclusive window used by both lanes.
- NCM-4 need not wait for the whole N4c and N4d programme.

**Advance, defer, stop.**
- **Advance to NCM-5 and N7b** when the approved targets are met within the stated uncertainty.
- **Apply the predeclared rule** to an inconclusive result.
- **Stop an arm** if EI exactness fails.
- **Close the branch** if the targets are clearly missed at both contexts and the CPU alternative serves the auxiliary work as well. A negative result is useful and does not block the runtime.

**Expected decision.** Whether auxiliary work on the Neural Engine path alongside EI justifies an EI adapter (N7b), and what Core ML adds (input to NCM-6).

**Minimal first experiment.** EI decode at 4K and at 32K under three conditions: alone, sequential with MiniLM, and concurrent with MiniLM. MiniLM runs under each of the Core AI preference and CPU-only, over a matched request mix.

### NCM-5 — Representative auxiliary workload

**Status.** Proposed.

**Scope.** NCM-5 qualifies one auxiliary workload end to end, such as embedding or reranking a realistic request mix, on the route that NCM-4 favours. It reports correctness, throughput and cost against the CPU alternative.

**Dependencies.** NCM-4.

**Stop** if the CPU alternative matches it on useful work.

### N7b — EI auxiliary application

**Status.** Proposed (consumer decision). This is the revision 0.1 entry, retained.

**Scope.**
- Select one embedding or reranking workload before considering speculation.
- Freeze the EI baseline, the model, the tokenizer, the prompt IDs, the precision and the workload.
- Exercise contention, unsupported policy, an unavailable provider, cancellation and rollback to EI alone.

**Dependencies.**
- NCM-4 and NCM-5.
- An approved EI baseline.
- N5b, for a production asynchronous integration.

**Exit.** EI decides whether to adopt an optional adapter. The adapter must be removable without changing EI's baseline execution.

### NCM-6 — Provider adoption

**Status.** Deferred until NCM-4 and NCM-5 evidence exists.

**Scope.** Decide whether Core ML becomes a second DynamisNPU provider. Adoption depends on three things:
- a demonstrated practical benefit over Core AI for a named workload;
- operational cost;
- maintainability.

A second provider also reopens the provider-interface decision in the architecture, §10.

This roadmap does not promise 0.2.0 or any other release.

## 7. Track C — Expand only where justified

Explicit copies remain the correctness baseline in every Track C phase. Claim zero-copy only where it is demonstrated, and add no shared transport module without that evidence.

| ID | Status | Real dependencies | Retained exit (revision 0.1) |
|---|---|---|---|
| N5b Asynchronous completion and cancellation | Proposed | N3. A consumer need, for example N7b in production. N5a for stateful calls | No released buffer is reused before confirmed completion. Each invocation has one terminal disposition. Synchronous access remains the reference and the rollback path |
| N5a Stateful sessions and specialization reuse | Proposed | N3. A model that needs state, for example N7c. Core AI state views qualified on this SDK | State isolation and lifecycle evidence against a fresh-session control. If reset cannot be proven, require disposal and recreation |
| N6b GPU buffer interoperability | Proposed (conditional) | N2 and N5b. A need demonstrated by NCM-4 or N7b. Agreement with the DynamisGPU owner | Correct data and ownership at each boundary. Keep the explicit-copy route if sharing is unavailable or brings no system benefit |
| N7a NNJava exported-model fidelity | Proposed (consumer decision) | N3 and N4a (done). A nominated NNJava model with a reproducible export | A model-specific qualification record and an adoption decision owned by NNJava |

### N7d — Exploratory speculative drafting with a Neural Engine draft model

**Status.** Proposed. Live investigation is blocked until EI-IRX-3 has succeeded and NCM-4 has results. It is the second cross-project gate (§8). No production integration is committed.

**Question.** Can a small draft model on a public Neural Engine route, verified by EI's ordinary Metal target decode, raise net request throughput while preserving EI's exactness contract?

**Baseline.**
- Ordinary Metal target decode with speculation off.
- EI's applicable draft baseline, as EI defines and qualifies it.

**Variants.**
- A Neural Engine-preferred draft model with Metal verification.
- A CPU-only draft model with Metal verification, as a control.
- EI's own drafter.

**Metrics.**
- Acceptance and rejection rates.
- Repair cost.
- The cost of synchronizing state between draft and target.
- Interference with target decode, measured by the NCM-4 method.
- Energy.
- Net request throughput at matched outputs.

**Correctness.**
- Draft logits may differ.
- Target verification must preserve EI's exactness contract: full logits, emitted tokens, committed KV and the sampled stream.
- Stop an exact-mode arm on reproducible divergence.
- EI's A5 downside gate and A6 amendment rule, as recorded in EI's roadmap (merged in ExpressoInference PR #36), are preserved unchanged. They are separate from the exactness contract.

**Dependencies.**
- A successful EI-IRX-3 (owned by EI), with A5 and A6 as EI's roadmap records them.
- NCM-4.
- A draft model whose tokenizer is compatible with the target.

**Relation to earlier decisions.**
- *ND1:* N7d keeps the target on Metal and uses only public routes, so it is consistent with ND1's stop on moving the target's decode path to the Neural Engine.
- *NCM-0:* NCM-0 deferred "EI value"; N7d is where that value would be tested.

**Advance, defer, stop.**
- **Stop** on reproducible exact-mode divergence.
- **Stop** if net throughput does not exceed the best baseline under EI's downside rules.
- **Defer** if NCM-4 shows that concurrent Neural Engine work costs EI more than the provisional targets allow.

**Expected decision.** Whether Neural Engine drafting merits an EI-owned proposal.

**Minimal first experiment.**
- To run only after both gates.
- One draft model, one context (4K), EI-IRX-3's draft width.
- Exact mode only, against speculation off and against EI's drafter.

### N7c — Hybrid prefill and decode

**Status.** Deferred, as longer-term research.

**Prerequisites.**
- Equivalent model artifacts on both paths.
- Matching position and RoPE semantics.
- A compatible, or explicitly convertible, state contract.
- Measured transfer costs.
- Exactness.

**Dependencies.**
- *Engineering:* N5a and N6b.
- *EI:* an approved state contract.

Historical LiteRT comparisons, such as ANE-1 in the concept, cannot forecast EI gains.

**Exit (revision 0.1).** A correct continuation and a measured benefit against the strongest single-path baseline. If the platform hides required state, record the limitation and stop.

### ND2 — Direct-route prototype

**Status.** Deferred.

ND0 and ND1 established that the private route compiles graphs through Apple's compiler; it does not give kernel-level control. The decisions were:
- **Placement control:** not established.
- **Performance:** undetermined. Only dispatch overhead is plausibly reducible.
- **Decode-path offload:** stopped.
- **Distribution:** stopped, pending legal review.

**Reopening condition.** A specific limitation of the public frameworks, measured in NCM-3 or N4c (for example, per-call dispatch overhead), that a direct route could plausibly remove.

**If reopened.** ND2 is a clean-room, process-isolated harness outside DynamisNPU:
- ABI 2 and the public API are unchanged;
- nothing is distributed;
- private interfaces never enter any distribution.

## 8. Parallel development

ExpressoInference and DynamisNPU develop independently. NPU research is no global prerequisite for EI work, and EI work is not a prerequisite for NPU measurement. This document authorizes no work in either lane.

```mermaid
flowchart LR
  subgraph EI["ExpressoInference lane (EI-owned)"]
    R01[EI-R0/R1 restart correctness] --> COR[Further EI correctness work]
    P4[Phase 4 planning] --> IRX3[EI-IRX-3 diagnostic]
    COR --> IRX3
    IRX3 --> P4X[Phase 4 exit: A5, A6]
    BASE[Frozen decode baseline at 4K and 32K]
  end
  subgraph NPU["DynamisNPU lane"]
    CLOSE[NCM-2R2 closeout] --> SCI{{Scientific gate: planning}}
    SCI --> PLAN[NCM-3.1 plan freeze]
    PLAN --> OPS{{Operational gate: live-qualified supervisor, budget, exclusion, idle controls, authorization}}
    OPS --> NCM3[NCM-3.1 anchor latency]
    NCM3 --> MINI[MiniLM placement check]
    NCM3 --> N4C[N4c initial sweep]
    N4C --> N4D[N4d one transformation]
    SAMP[Energy sampler qualification] --> EN[NCM-3 energy]
    NCM5[NCM-5] --> N7B[N7b EI auxiliary]
    NCM5 --> NCM6[NCM-6 provider adoption]
  end
  NCM3 --> G1{{Gate 1: NCM-4}}
  MINI --> G1
  BASE --> G1
  G1 --> NCM5
  G1 --> G2{{Gate 2: N7d}}
  IRX3 --> G2
```

**Cross-project gates.**

1. **NCM-4** needs:
   - an EI-approved frozen decode baseline at 4K and 32K;
   - EI's agreement on its exactness checks;
   - NCM-3.1;
   - the MiniLM placement check.
2. **N7d** needs:
   - successful EI-IRX-3 evidence (EI-owned);
   - NCM-4 results;
   - EI's exactness contract;
   - EI's A5 and A6 rules, preserved unchanged. They are not part of the exactness contract.

**Engineering dependencies against Mac conflicts.** The arrows above are engineering dependencies. The two lanes also compete for one M4 Max:
- for timed or exclusive work;
- for long CI runs on its self-hosted runner;
- for measurement windows.

Those are temporary scheduling conflicts, settled by host admission and bookings; they are not dependencies. Neither lane waits for the other except at the two gates.

**Next work** (not authorized by this table):

| Lane | Work | Kind | Depends on | Decision |
|---|---|---|---|---|
| NPU | NCM-2R2 closeout | Evidence housekeeping, delivered for review | — | Astra and Larry accept |
| NPU | NCM-3 plan freeze | Engineering, no host time | Scientific gate: acceptance of NCM-2R2's ADVANCE to planning | Larry commissions |
| NPU | Energy sampler qualification | Engineering, short attended host check | Needed only for energy scoring. Attended first; an unattended identity separately | Larry commissions |
| NPU | NCM-3.1 anchor latency | Exclusive host time | Scientific: a reviewed, frozen plan. Operational: a live-qualified, authorized supervisor; a validated budget; continuous exclusion; idle and display controls; fresh admission. No sampler (latency only) | Larry, for each live run |
| NPU | MiniLM placement check | Exclusive host time | NCM-3 harness | After NCM-3.1 |
| NPU | N4c initial sweep | Engineering, then host time | NCM-3 harness | After NCM-3.1 |
| EI | EI-R0/R1, further correctness work, Phase 4 planning | EI engineering | EI's own gates | EI owners |
| EI | EI-IRX-3 | EI diagnostic | EI's stated prerequisites | EI owners (not authorized) |
| Both | NCM-4 | Cross-project | Gate 1 | Larry, with EI owners |
| Both | N7d | Cross-project | Gate 2 | Larry, with EI owners |

## 9. N8 — Distribution and release decision

N8 applies to each proposed feature set. A candidate is identified by its Java artifacts, native bridge, model fixture, supported platform matrix and exact evidence bundle.

| Release check | Evidence required |
|---|---|
| Clean installation | External JDK 25 consumer with verified Java and native artifact identities, documented native access and no privileged runtime dependency |
| Platform support | Tested OS/SDK/architecture combinations, load and ABI failures, unsupported-host behavior, signing and distribution decisions |
| Reproducibility | Immutable source revisions, build instructions, dependency manifest, artifact checksums, differences explained and fixture rights reviewed |
| API and lifecycle | Compatibility policy, examples, cleanup tests, supported shapes and dtypes, concurrency limits and error handling |
| Claims | Named model and device evidence, fallback limitations, separate performance and energy dispositions |
| Recovery | Previous accepted artifacts or removal procedure, backward-compatible receipt reader policy and cache invalidation plan |

**Release outcomes.**
- **Bridge preview** after N3, for review and testing only.
- **First NPU-qualified distribution** after N4a and N8. It needs attributable placement evidence, which no public route has yet provided. 0.1.0 was therefore released as a bridge with explicit unknowns, not as an NPU-qualified distribution.
- **Later extensions** repeat N8 for the precise capabilities they include:
  - an efficiency claim requires N4b / NCM-3;
  - stateful, concurrent, interoperability and consumer claims each require their own gates.

Release approval, versioning, public distribution and downstream adoption remain separate decisions for Larry.

## 10. Decisions for Larry

1. Accept or amend this revision. It replaces revision 0.1 as the single roadmap.
2. Whether to act on NCM-2R2's ADVANCE by commissioning the NCM-3 plan freeze, and whether Core ML stays in NCM-3 as a comparator arm.
3. Whether to qualify the energy sampler now, and by which route. It is needed only for energy scoring. Recommended: attended qualification first; any later unattended identity qualified separately.
4. Whether to adopt the provisional NCM-4 targets, amended or unchanged, before any NCM-4 measurement. This is to be agreed with EI's owners.
5. Whether ND2 stays deferred under the stated reopening condition.
