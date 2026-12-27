# Stateless Java 25 local candidate

DynamisNPU provides stateless Java 25 access to Apple Core AI on the tested Apple silicon configuration. Applications can request CPU-only execution or express a preference for the Neural Engine. Core AI may use other devices, including the GPU, under the preference. The library cannot identify the physical device used for an individual invocation.

## Installation

Use an arm64 JDK 25 and the qualified macOS configuration. The proposed Maven coordinates are org.dynamisengine:dynamis-npu. The local release candidate uses 0.1.0. The proposed first public release is org.dynamisengine:dynamis-npu:0.1.0 through Maven Central, subject to the release owner’s publication decision. A version change alters the artifact and requires renewed identity checks. Set JAVA_HOME to your JDK, N8_DIST to the unpacked distribution, and N8_REPO to a dedicated empty directory. Run these commands from outside the source tree.

    sh "$N8_DIST/install.sh" "$N8_REPO"
    sh "$N8_DIST/quickstart.sh"

The first command verifies the distribution manifest and installs the JAR and consumer POM into standard Maven repository layout. The second runs the bundled external source example using only JDK 25 and that installed module. With no arguments it prints the loaded ABI and native payload digest. With six arguments it makes a CPU-only prediction on your own licensed single-input model: asset path, function name, input binding, ScalarType, comma-separated shape and raw little-endian input file. See Example.java. Use the module native-access flag shown in quickstart.sh. JDK 25's default warning for restricted access may become a denial with stricter launch settings.

## Data and lifecycle

Inspect the asset and obtain its declared bindings before preparing the model. Pass all required named inputs with their declared shape and dtype. A byte array supplied to Tensor.of is copied. Returned tensors own their data and survive session teardown. Explicit TensorView transfers accept checked byte strides and offsets. Inputs may repeat elements. Writable output views must be nonoverlapping, writable and live; interrupted output copies may have modified a prefix or subset of destination elements. Discard the destination or retry into a fresh view. The transport ledger counts completed and observable partial movement at the bridge boundary. Internal provider copies and queue time remain unknown. Close sessions and models with try-with-resources. Concurrent calls on a busy session can be refused. Inspect status and stage before reading outputs. Unenforceable require-ANE and exclude-GPU requests refuse before submission. The separate explicit CPU alternative requires caller consent.

## Evidence and recovery

A receipt in schema dynamisnpu.prediction/2 records caller and build identity. Retain its original bytes. A reader should verify a recognized schema before interpreting any fields, preserve unknown schemas as opaque evidence, and report unsupported versions. Historical N4a was O-4. The fresh O-5 result applies to temporal association on the named FP16 SwiGLU fixture. Invocation-level physical ownership and isolated-call sensitivity remain open. N4b completed 1,108 diagnostic predictions. Two memory samples during a 1,000-cycle soak cannot establish absence of leaks. Latency and energy remain unqualified.

Quit the consuming JVM. For the dedicated empty repository used above, rollback removes exactly the candidate files and the now-empty version directory:

    sh "$N8_DIST/remove.sh" "$N8_REPO"

The JVM extracts the pinned dylib in a per-process private temporary directory and registers normal-exit cleanup. Other processes may have independent extractions. Restore any prior application dependency or launch configuration before restarting. Leave operating-system and provider caches under their owners' control. No cache purge is required. To reinstall, repeat the install and quickstart commands in a fresh JVM.

## Distribution boundary

No model or fixture is supplied in the local distribution. The example takes a user-supplied model. LICENSE contains the Apache License 2.0 text that the POM names, and NOTICE carries the copyright notice. Both are included in every JAR under META-INF. The runtime JAR bundles no third-party code. The Javadoc JAR carries jQuery, jQuery UI and JDK documentation notices under their own licenses in its legal directory. The dylib links installed system frameworks. No Apple framework is redistributed. The payload digest detects changed bytes relative to the manifest. A separately authenticated distribution, a signing decision, downloaded-package quarantine verification and a clean-machine test remain release-owner gates. The local candidate is supplied privately for review.
