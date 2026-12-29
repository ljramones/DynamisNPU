# 01 · Hello, NPU: discover the runtime

**Objective.** Check that the bundled native bridge loads, verifies and negotiates on this Mac, and print what Core AI reports. No model is needed.

**Prerequisites.** [Getting Started](../../docs/Getting-Started.md) through “Download and verify the release” (the JAR). The fixture is not used.

**Working directory:** `npu-work`.

## Run

```sh
javac --release 25 --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  -d classes/01-hello-npu examples/01-hello-npu/HelloNpu.java
```

```sh
java --module-path dynamis-npu-0.1.0.jar --add-modules org.dynamisengine.npu \
  --enable-native-access=org.dynamisengine.npu -cp classes/01-hello-npu HelloNpu
```

## Expected output

```text
Java 25.0.4+7-LTS on Mac OS X 27.0.1 (aarch64)
Runtime available: yes
Bridge ABI: 2
Bridge SHA-256: b08cb133c1044ab2f534a68e5095e77ca6171a206d28a5835b3bafe53cd909cb
Bridge source: resource, digest pinned: true
Bridge features: status-on-every-call, generation-handles, call-leases, policy-refusal, checked-layout, library-identity
macOS: Version 27.0.1 (Build 26A434)
Core AI device architecture: h16c
Compute units Core AI reports: cpu, gpu, neuralEngine
Enforceable restrictions: cpu-only
Discovery is not accelerator qualification: placement is decided by Core AI per model.
```

## Explanation

`NpuRuntime.isAvailable()` never throws. When it returns false, `unavailableReason()` gives a typed reason, and the program prints it and exits with status 3 instead of crashing.

The bridge is extracted from the JAR into a private temporary directory, and its SHA-256 is checked against the digest pinned in the JAR before it is loaded (`digest pinned: true`). ABI 2 is the native interface version this release negotiates.

**Discovery is not qualification.** `neuralEngine` in the compute-unit list means Core AI reports one on this Mac. It does not mean a model will run there: Core AI decides placement per model, and the library cannot observe it. Only `cpu-only` is an enforceable restriction.

The program prints selected fields from `NpuRuntime.runtimeInfoJson()`. It omits the extracted library's path, which is a private temporary location.

**Common failure.** `DynamisNPU runtime unavailable: UNSUPPORTED_PLATFORM`, exit status 3: an Intel Mac, an x86_64 JDK under Rosetta, or not macOS. Use an arm64 JDK 25 on Apple silicon.

**Next:** [02-inspect-model](../02-inspect-model/README.md).
