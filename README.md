# DynamisNPU

DynamisNPU is a Java 25 runtime for executing compatible models through public neural acceleration APIs. It starts with Apple Core AI on Apple silicon, and calls Core AI through the Foreign Function and Memory API, a small versioned C ABI and a Swift bridge.

**Status: N0 feasibility.** On the CPU control arm, a Java call matches an independent native Swift caller bitwise. The Neural Engine arm and placement evidence are pending. See [docs/n0/N0-STATUS.md](docs/n0/N0-STATUS.md).

## Requirements

- macOS 27 on Apple silicon, with Xcode and the macOS 27.2 SDK (Core AI)
- JDK 25 and Maven 3.9+

## Build and test

```sh
mvn verify
```

The `native-macos` profile activates on Apple silicon. In `generate-resources` it builds three things:

- `libdynamis_npu.dylib`, packaged in the jar under `native/macos-aarch64/`
- `npu-native-check`, the independent Swift comparator
- `abi_check`, a C program that drives the library through the header alone

The test phase runs `abi_check` and the JUnit suite. Default tests use the CPU-only policy. The Neural Engine test runs only with `-Ddynamisnpu.neural-engine=true`.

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

A `ComputePolicy` is a request. `PlacementRecord` reports availability, the request and the specialization source separately from planned and observed placement, which Core AI does not expose publicly.

## Layout

| Path | Contents |
|---|---|
| `native/include/dynamis_npu.h` | The C ABI (version 1) |
| `native/Sources/DynamisNPUBridge` | Swift implementation of the ABI over Core AI |
| `native/Sources/NativeCheck` | `npu-native-check`: asset inventory, and the native comparator |
| `native/tests/abi_check.c` | Header-level ABI and lifecycle check |
| `src/main/java/org/dynamisengine/npu` | Java runtime |
| `src/main/java/org/dynamisengine/npu/probe` | `N0Probe`: writes an evidence receipt for one policy arm |
| `fixtures/` | The `tiny-mlp-v1` Core AI fixture and its generator |
| `evidence/n0/` | Step 1 inventory and the CPU control arm receipt |

## Scope

DynamisNPU is independent of DynamisGPU and BurrToken. It reuses their bridge conventions, not their code. Applications keep their own model policy, sampling, KV ownership and replay. This runtime never substitutes one model for another. Shared buffers and other NPU vendors come later: shared buffers once tensor compatibility and device synchronization have been demonstrated, and other vendors once a second backend can test the abstraction.

## License

Apache License 2.0.
