# DynamisNPU

## Release 0.1.0

DynamisNPU 0.1.0 is a stateless JDK 25 Java bridge to Apple Core AI. It is distributed through [GitHub Releases](https://github.com/ljramones/DynamisNPU/releases/tag/v0.1.0) with SHA-256 checksums. There are no detached release signatures, and it is not published to Maven Central.

Applications can request CPU-only execution or express a preference for the Neural Engine. Core AI controls actual placement. The preference permits fallback to other devices, including the GPU, and the library cannot tell which device ran a given call.

| | |
|---|---|
| Coordinates | `org.dynamisengine:dynamis-npu:0.1.0`. Apache License 2.0, Copyright 2026 Cognitive Dynamics Inc. |
| Downloads | [runtime JAR](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/dynamis-npu-0.1.0.jar), [sources](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/dynamis-npu-0.1.0-sources.jar), [Javadoc](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/dynamis-npu-0.1.0-javadoc.jar), [POM](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/dynamis-npu-0.1.0.pom), [distribution ZIP](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/dynamis-npu-0.1.0-distribution.zip), [INSTALL.md](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/INSTALL.md), [Example.java](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/Example.java), [SHA256SUMS](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/SHA256SUMS) |
| Minimum | Apple silicon Mac, macOS 27.0, an arm64 JDK 25 |
| Tested | Apple M4 Max (Mac16,5), macOS 27.0.1 (26A434), Temurin 25.0.4+7 |

To download, verify and run the example:

```sh
mkdir dynamis-npu-0.1.0-download && cd dynamis-npu-0.1.0-download
base=https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0
for f in dynamis-npu-0.1.0.jar dynamis-npu-0.1.0-sources.jar dynamis-npu-0.1.0-javadoc.jar \
         dynamis-npu-0.1.0.pom dynamis-npu-0.1.0-distribution.zip INSTALL.md Example.java SHA256SUMS; do
  curl -fsSLO "$base/$f" || break
done
shasum -a 256 -c SHA256SUMS
```

```sh
export JAVA_HOME="$(/usr/libexec/java_home -v 25)"
"$JAVA_HOME/bin/java" --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu Example.java
```

The example prints `ABI 2 resource b08cb133c1044ab2f534a68e5095e77ca6171a206d28a5835b3bafe53cd909cb`. [INSTALL.md](https://github.com/ljramones/DynamisNPU/releases/download/v0.1.0/INSTALL.md) covers the rest:

- local Maven installation with the sources and Javadoc;
- a consumer POM;
- offline use;
- expected output;
- removal.

**New to DynamisNPU?** [Getting Started](docs/Getting-Started.md) goes from download to a checked prediction. Ten runnable [examples](examples/README.md) follow: nine with the tiny test model, and [lesson 10](examples/10-sentence-embeddings/README.md), which ranks text by meaning with a real sentence-embedding model (a one-time Python 3.11 conversion step and its own tokenizer JAR, BurrToken 2.2.0; at most 128 tokens per text). The [Developer Guide](docs/Developer-Guide.md) explains the rules and limits.

**Support limits**

- **Supported use.** Qualified only on the tested configuration, for standalone Java use.
- **Native library.** It is ad hoc signed, and the loader checks its SHA-256 before loading it. Re-signing it changes its identity, so it is no longer this release. Bundling it in a hardened or notarized macOS application is unqualified.
- **What ships.** The library links to macOS system libraries and includes compiler-emitted Swift runtime portions, as the [rights inventory](docs/release/0.1.0/RIGHTS.md) documents.
- **Claims.** None about placement, performance or energy.

**Tagged source versus `main`.** The tag `v0.1.0` points to the qualified release commit `ad5823200f98fbc955374aba3dc5aade15b2f901` (tree `75c86bd92f3a2d686599885b289ada47a38a064d`). With the recorded toolchain, its build is byte-reproducible. That toolchain is Xcode 27.2 (27B52), Swift 6.4.2, Maven 3.10.3 and Temurin 25.0.4. This README and other documentation on `main` may be newer than the tagged source. The files at the tag are unchanged.

[Release notes](docs/release/0.1.0/RELEASE-NOTES.md) · [Platform matrix](docs/release/0.1.0/PLATFORM.md) · [Installation, API limits and recovery](distribution/RELEASE.md)

## Documents

| Document | Revision | Covers |
|---|---|---|
| [Concept](docs/concept/DynamisNPU-Concept.md) | 0.1 | Purpose, scope, ownership boundaries and execution evidence. The architecture and roadmap cite it as their approved baseline. |
| [Architecture](docs/architecture/DynamisNPU-Architecture.md) | 0.1, proposed for review | Components, lifecycle, ABI and error contract, tensor and memory rules, execution policy, receipt schema and consumer integration |
| [Roadmap](docs/roadmap/DynamisNPU-Roadmap.md) | 0.1, proposed for review | Phases N0 to N8, their prerequisites, exit gates and release outcomes |

## Status at N0 (historical)

This section describes the project at N0, before the 0.1.0 release above. The code on `main` was built under an earlier N0 feasibility brief, which asked for one Java call as well as the native route. In the roadmap's terms it covers N0's native reference plus an exploratory slice of N1 to N3. It does not count as passing any of N1 to N3.

- **CPU control:** passes. A Java call loads, specializes, inspects, runs and closes a small Core AI model. Its outputs are bitwise identical to an independent native Swift caller.
- **Neural Engine preference:** not yet run.
- **Placement evidence:** unresolved. The public Core AI API reports requested placement only, and the only restriction it can enforce is CPU-only.
- **Prior-art review (N0.1):** draft for review ([docs/n0/N0.1-Prior-Art-Review.md](docs/n0/N0.1-Prior-Art-Review.md)). Core AI is a public route that LiteRT and ExecuTorch also build on, with the same Swift and C bridge shape. It cannot exclude the GPU, and it reports placement only through Instruments traces.
- **Still open for the roadmap's N0 exit:** the Neural Engine run (N0.4) and a placement evidence plan, including whether a recorded Core AI trace can attribute Neural Engine activity to a single invocation.

Details: [docs/n0/N0-STATUS.md](docs/n0/N0-STATUS.md).

## Roadmap

The core path builds and qualifies one stateless function call end to end:

| Phase | Deliverable |
|---|---|
| N0 | Feasibility, prior art, native fixture and qualification plan |
| N1 | JDK 25 bridge, discovery and ABI lifecycle |
| N2 | Tensor contract and explicit-copy reference |
| N3 | End-to-end stateless Java inference: a bridge preview |
| N4a | Placement evidence, fallback and receipts: required before any Neural Engine claim |
| N8 | Packaging, independent verification and release, repeated for each distribution |

These extensions are optional and gated separately:

- **N4b:** performance and energy measurement. Required for any efficiency claim.
- **N5a and N5b:** stateful sessions and asynchronous completion.
- **N6a and N6b:** concurrent GPU and NPU workloads, and GPU buffer interoperability.
- **N7a to N7c:** NNJava export fidelity, EI auxiliary inference, and hybrid prefill and decode research.

None of these phases becomes a prerequisite for EI or NNJava work. Each gate ends as Pass, Partial, Blocked or Stop.

## Why

The immediate opportunity is to use the Apple Neural Engine (ANE) alongside existing Metal workloads. Two examples:

- A Java application runs a passage reranker while ExpressoInference (EI) generates text on the GPU.
- NNJava compares a trained model with an exported inference artifact on the same Mac.

Both need the same model loading, tensor handling and execution evidence. Neither should have to manage Swift objects or native pointers.

The December 2026 ANE-1 study ran two LiteRT paths, with distinct Gemma 4 E2B artifacts, on an M4 Max: 16,000 input IDs and 128 generated IDs per request.

- **Core AI started sooner.** It delivered the first visible text about a second earlier: 3.749 s against 4.806 s.
- **Metal finished sooner.** It completed the fixed workload about half a second earlier: 6.043 s against 6.567 s.
- **Energy is still a research question.** A post hoc reconstruction estimated 13.22× more above-idle rail energy for Metal than for Core AI. The frozen analysis qualified no energy readings, and both paths produced truncated answers.

No ANE-1 figure is a DynamisNPU performance claim or release target. See section 2 of the [concept](docs/concept/DynamisNPU-Concept.md) for the caveats.

## Scope

A JDK 25 caller should be able to:

1. **Discover** which backend, hardware targets and execution features the host offers.
2. **Inspect** an artifact's functions, tensor signatures, supported shapes and state requirements before committing substantial resources.
3. **Prepare** a model for an explicit execution preference, keeping preparation distinct from execution, and reuse compatible prepared assets.
4. **Execute:** supply validated inputs, invoke a function, retrieve outputs and release resources predictably.
5. **Isolate** mutable state between sessions, and report what can be reset, exported or shared.
6. **Account for the run:** obtain an execution receipt that separates caller intent, framework decisions, measured activity and unknowns.

The library does not cover:

- **Consumer responsibilities:** tokenization, chat rendering, sampling, retrieval, training and request scheduling.
- **Things version 1 will not promise:** arbitrary ANE kernel programming, automatic model conversion, transparent GPU substitution or cross-device numerical identity.

## Place in the Dynamis ecosystem

| Project | Owns |
|---|---|
| **DynamisNPU** | Model execution from Java, platform bindings, artifact compatibility, specialization, tensor bindings, session state, completion and execution evidence |
| **DynamisGPU** | GPU devices and resources, buffers, command recording, submission, synchronization and GPU diagnostics |
| **DynamisMLKernels** | Reusable mathematical operations, kernel implementations, supported layouts, numerical contracts and reference tests |
| **ExpressoInference** | Inference semantics, tokenizer integration, prefill, decode, KV policy, sampling, streaming and replay |
| **NNJava** | Model definition, training, autodiff, checkpoints, export semantics and reference outputs |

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

DynamisNPU builds and runs without the other four projects. Consumer-side adapters translate tensor descriptions at the boundary. A future GPU interoperability module may depend on both DynamisNPU and DynamisGPU, but it stays outside both cores.

Some ownership questions are easy to get wrong:

- **Work Core AI schedules on the GPU.** Core AI controls its own execution, and DynamisNPU reports whatever evidence is available. DynamisGPU owns only commands submitted through its own APIs.
- **KV cache.** EI owns the meaning of positions and committed tokens. DynamisNPU owns only the lifetime of opaque state that its backend creates.
- **Energy-saving routes.** The application or EI chooses among qualified alternatives. DynamisNPU supplies capability and execution evidence, and benchmark tools own power sampling.
- **Incompatible models.** DynamisNPU rejects them. It never substitutes another model.

## Execution evidence

A preferred Neural Engine can still let operations run elsewhere, so each claim carries its level of evidence, in a separate field:

| Evidence | Establishes | Does not establish alone |
|---|---|---|
| Available | The host exposes a compute-unit kind | That a particular model can use it |
| Requested | The caller selected a policy | That the framework honored it |
| Planned | The backend reports an intended assignment | That this invocation ran there |
| Observed | A trace, event or counter gives evidence within a stated scope | Exclusive placement beyond that scope |
| Unknown | Required evidence was unavailable | Success or failure of placement |

The design also requires fail-before-submit behaviour. If a caller forbids a compute unit and the backend cannot enforce that, the request must be rejected before submission. For example, a caller may forbid the GPU because EI is occupying it. A later diagnostic cannot undo interference with an existing workload.

**Current implementation.**
- `PlacementRecord` reports availability, the requested policy and units, and whether the specialization came from Core AI's cache.
- Planned placement is always `unknown`, and observed execution is always `not observed`, because public Core AI exposes neither.
- The only restriction Core AI's public options can enforce is CPU-only. Rejecting other restrictions before submission is not implemented yet.

## Design principles

- **JDK 25 and FFM.** A Swift bridge exposes a versioned C ABI. Swift objects, framework objects and platform errors stay behind it. Ordinary inference needs no administrator privileges.
- **Apple Core AI first.** Portability to other NPU vendors is preserved, but deferred until a second backend can test the abstraction.
- **Independent operation.** There is no mandatory dependency on DynamisGPU, DynamisMLKernels, ExpressoInference or NNJava.
- **Explicit placement reporting.** Requested, planned and observed execution are never conflated.
- **Synchronous reference first.** Explicit copies, synchronous Java calls and one invocation per session form the reference against which asynchronous execution, state reuse and shared memory are later tested.
- **Explicit memory claims.** Begin with explicit copies. Claim zero-copy only for a boundary actually demonstrated, and report copies, reformats and opaque internal movement separately.
- **Separate numerical comparisons.** Java against native Swift isolates bridge correctness. An exported model against its original reference measures conversion and execution drift. EI's exact paths, frozen captures and contract v2 are unchanged.
- **Energy efficiency is a first-class research objective.** It is reported separately from latency and answer quality, and published only under a prospectively frozen, rehearsed protocol.
- **GPU/NPU interoperability goes through separately qualified integration mechanisms,** not through either runtime's core.

## Requirements

- macOS 27 on Apple silicon, with Xcode and the macOS 27.2 SDK (Core AI)
- JDK 25 and Maven 3.9+

## Build and test

```sh
mvn verify
```

On Apple silicon the `native-macos` profile builds three native artifacts:

- `libdynamis_npu.dylib`, packaged in the jar under `native/macos-aarch64/`.
- `npu-native-check`, the independent Swift comparator and asset inventory.
- `abi_check`, a C program that drives the library through the header alone.

The test phase runs `abi_check` and the JUnit suite. Default tests use the CPU-only policy. The Neural Engine test runs only with `-Ddynamisnpu.neural-engine=true`, which is reserved for the host's accelerator benchmark procedure.

Applications on the class path need `--enable-native-access=ALL-UNNAMED`. The `dynamisnpu.native.library` system property overrides where the bridge library is found.

## Use

```java
try (NpuModel model = NpuRuntime.load(Path.of("model.aimodel"), ComputePolicy.CPU_ONLY);
     NpuSession session = model.openSession("main")) {
    FunctionSignature signature = session.signature();
    Map<String, Tensor> outputs = session.run(Map.of("x", Tensor.ofFloat32(shape, values)));
    PlacementRecord placement = model.placement();   // requested, not observed
}
```

## Layout

| Path | Contents |
|---|---|
| `native/include/dynamis_npu.h` | The C ABI (version 1) |
| `native/Sources/DynamisNPUBridge` | Swift implementation of the ABI over Core AI |
| `native/Sources/NativeCheck` | `npu-native-check`: asset inventory and native comparator |
| `native/tests/abi_check.c` | ABI and lifecycle check at the header level |
| `src/main/java/org/dynamisengine/npu` | Java runtime |
| `src/main/java/org/dynamisengine/npu/probe` | `N0Probe`: writes an evidence receipt for one policy arm |
| `fixtures/` | The `tiny-mlp-v1` Core AI fixture and its generator |
| `evidence/n0/` | Step 1 inventory and the receipt from the CPU control arm |
| `docs/concept/` | Project concept |
| `docs/architecture/` | Architecture |
| `docs/roadmap/` | Phased roadmap |
| `docs/n0/` | N0 feasibility status and the N0.1 prior-art review |

## License

Apache License 2.0. Copyright 2026 Cognitive Dynamics Inc. See `LICENSE` and `NOTICE`.
