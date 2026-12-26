# Stateless Java 25 preview

Discover ABI support with NpuRuntime.isAvailable and inspect the package with ModelArtifact.inspect.
Keep its contents immutable through preparation and use. Inspection fingerprints regular files in lexical
relative-path order. A row consists of the UTF-8 relative path, NUL, the lowercase file SHA-256 and LF.
Links and special files are refused. Select an explicit ComputePolicy and call artifact.prepare(policy).
Read the model’s functionNames and signature before opening a session. Declared negative dimensions describe
dynamic bindings. A prediction's tensor descriptors record concrete runtime dimensions.

NpuSession.predict owns the complete request through validation, submission, output copies and receipt creation.
It returns a fresh Prediction with immutable owned tensors and JSON evidence. A failed prediction has a typed
status, a stage and empty outputs. Closed or busy sessions refuse entry before an invocation begins.
Thrown errors from caller-provided maps retain existing Java semantics. Validate the declared inputs, outputs and state
list before predicting. A stateful request fails validation. Existing bridge layout refusals remain typed.
Close sessions before their model using try-with-resources. Legacy load/run callers keep their original API.
Receipts require preparation from an inspected ModelArtifact. They include input/output byte hashes, descriptors,
per-invocation and cumulative transfer totals, build and library identities, policy and observer facts.
A directory of loose classes reports its build form explicitly. Source archives without Git metadata identify
the source revision as unknown. The candidate distribution is validated from its packaged JAR.

The ledger now preserves 64 distinct undeclared binding/direction/route keys per session, each limited to 128 UTF-16
code units. Other refusals accumulate by direction and route under TransferLedger.REFUSAL_OVERFLOW, which contains
NUL. Declared names keep exact accounting independent of the refusal budget. Repeats of retained keys keep their
own totals. Existing B-1 copy and ownership rules are recorded in the N2 decision.

## Provider boundary

A single-file provider would implement inspection of its artifact and translate its descriptors and policy
capabilities during preparation. Named typed tensors, owned outputs, transfer direction, stage and typed status
retain their meanings. Such a provider could record explicit host/device movement or enforce an accelerator-only
policy when its API supports them. The Apple package layout, specialization path, cache source, dynamic NDArray
resolution and interleaving checks stay provider-specific. ABI 2 remains at 21 production symbols.
Production copy-seam bytecode and hook exclusion are checked in L1. Measure seam cost at the next performance gate.

## F5 and numerical criteria fixed before execution

Astra’s r0.2 F5 acceptance test reads “The N3.2 plan shows matched load paths or recorded sources on both sides”.
The archived direct Swift comparator uses AIModel(contentsOf:options:) and its cache origin is unknown. Run it for
the historical check in each arm. The independently compiled run-aligned route and the bridge both query the
cache using the same asset URL and SpecializationOptions value, then specialize on a miss. Record the actual
source separately. CPU uses .cpuOnly. Preferred uses preferredComputeUnitKind .neuralEngine with fallback.
Both retain default provider precision. The graph and logical I/O types are pinned. Internal arithmetic is unknown.

Require byte identity for y and top across Java and Swift and all repeats within each policy on the frozen x.
Check direct transport and raw output before scoring. Use the accepted N0 evaluator and constants on the same
fixture. Require 512 finite scores, 16 in-range row maxima and all 16 reference winners. Use
abs(observed-reference) <= atol + rtol * abs(reference) at every index, CPU (0.0001, 0), preferred (0.035, 0.0005).
Record both maximum errors, first difference, nonfinites, and row winners independently of the bitwise test.
A zero reference has relative error zero for equality and infinity for disagreement. Counts reconcile without
tolerance. Run CPU before preferred. Use three new Java processes with two new preparations per process and
six fresh aligned Swift processes per policy. The Swift executable runs once per process. Retain A/zero/A
repeats in each Java session. Placement remains unknown.

## Resource controls fixed before execution

Three CPU warmup load/run/close cycles precede 50 measured cycles. Sample physical footprint, open file
descriptors and private temporary files and bytes at every teardown. At the last warmup and final cycle allow
one second after requesting GC. Cap the Java heap at 128 MiB and direct buffers at 64 MiB. Abort above a
1 GiB physical footprint, 256 MiB of temporary data or 2048 files. Measured growth must stay below 256 MiB
footprint and 128 MiB temporary data, with at most 32 additional descriptors and 512 additional files.
Use normal memory pressure, nominal or fair thermal state and AC power throughout. Include a
bounded synthetic allocation refusal, a synthetic cache/load mismatch, a nil load and four contending
function loads. Sample the application-private fixture and temporary area. Provider-managed system cache
internals are opaque. Never evict shared cache entries.
