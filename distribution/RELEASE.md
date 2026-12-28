# DynamisNPU 0.1.0: installation, API limits and recovery

> This is the current documentation on `main`. The copy in the tagged source (`v0.1.0`) is unchanged; it was written for the local release candidate before publication.

DynamisNPU provides stateless Java 25 access to Apple Core AI on the tested Apple silicon configuration.

- Applications can request CPU-only execution or express a preference for the Neural Engine.
- Core AI controls actual placement. Under the preference it may use other devices, including the GPU.
- The library cannot identify the physical device used for an individual invocation.

## Installation

Version 0.1.0 is published as a GitHub release: <https://github.com/ljramones/DynamisNPU/releases/tag/v0.1.0>. It is not published to Maven Central.

1. Download the release files.
2. Verify them with `SHA256SUMS`.
3. Follow the release's `INSTALL.md`. It covers direct use with JDK 25, installation into a local Maven repository with the sources and Javadoc, a consumer POM, offline use, expected output and removal.

Use an arm64 JDK 25 and the tested macOS configuration. Use the module native-access flag that `INSTALL.md` shows. JDK 25's default warning for restricted access may become a denial with stricter launch settings.

The scripts in this directory (`install.sh`, `quickstart.sh`, `remove.sh`) belong to the qualified local-candidate procedure. They install the runtime JAR and POM from a staged candidate directory whose own `SHA256SUMS` lists them. The GitHub distribution ZIP does not contain them; use `INSTALL.md` instead.

With six arguments, `Example.java` makes a CPU-only prediction on your own licensed single-input model. The arguments are:

1. the asset path;
2. the function name;
3. the input binding;
4. the `ScalarType`;
5. the comma-separated shape;
6. a raw little-endian input file.

## Data and lifecycle

**Before preparing a model.** Inspect the asset and obtain its declared bindings. Pass all required named inputs with their declared shape and dtype.

**Tensors and views.**

- A byte array supplied to `Tensor.of` is copied.
- Returned tensors own their data and survive session teardown.
- Explicit `TensorView` transfers accept checked byte strides and offsets, and inputs may repeat elements.
- Writable output views must be nonoverlapping, writable and live.
- An interrupted output copy may have modified a prefix or subset of the destination elements. Discard the destination or retry into a fresh view.

**Transport ledger.** It counts completed and observable partial movement at the bridge boundary. Internal provider copies and queue time remain unknown.

**Sessions.**

- Close sessions and models with try-with-resources.
- Concurrent calls on a busy session can be refused.
- Inspect status and stage before reading outputs.
- Unenforceable requests, to require the Neural Engine or to exclude the GPU, are refused before submission.
- The separate explicit CPU alternative requires caller consent.

## Evidence and recovery

A receipt in schema `dynamisnpu.prediction/2` records the caller and the build identity. Retain its original bytes. A reader should:

- verify that the schema is recognized before interpreting any fields;
- preserve unknown schemas as opaque evidence;
- report unsupported versions.

No claim is made about the device that ran an individual call, or about latency, energy or general freedom from leaks.

**Rollback.** Quit the consuming JVM, then remove what you installed:

- **Installed with `INSTALL.md`:** follow its removal step.
- **Installed with the local-candidate scripts:** run `sh "$N8_DIST/remove.sh" "$N8_REPO"`. It removes exactly the candidate files and the now-empty version directory.

**Native library at run time.** The JVM extracts the pinned dylib into a per-process private temporary directory and registers normal-exit cleanup. Other processes may have independent extractions. Restore any prior application dependency or launch configuration before restarting. Leave operating-system and provider caches under their owners' control; no cache purge is required.

**Reinstall.** Repeat the installation in a fresh JVM.

## Distribution boundary

- **Models.** No model is included in the release. The tagged source contains small Apache-2.0 test fixtures under `fixtures/`.
- **License files.** `LICENSE` contains the Apache License 2.0 text that the POM names, and `NOTICE` carries the copyright notice. Both are included in every JAR under `META-INF`.
- **Runtime JAR.** It contains no third-party libraries. Its native library links installed macOS system libraries and frameworks, none of which is redistributed. It includes compiler-embedded portions of the Swift runtime under Swift's Runtime Library Exception; see `docs/release/0.1.0/RIGHTS.md`.
- **Javadoc JAR.** It carries jQuery, jQuery UI and JDK documentation notices, under their own licenses, in its `legal` directory.

## Native code signing

- The embedded arm64 native library is ad hoc signed. The loader checks its SHA-256 before loading it.
- Re-signing the library changes its bytes. The digest check then fails, and the result is no longer the released artifact.
- Developer ID signing and notarization are not part of 0.1.0. Bundling in a hardened or notarized macOS application remains unqualified.
- The quarantine test covered JAR extraction only. A clean second Mac and a browser-downloaded copy remain untested.

## Release channel

GitHub Releases, with SHA-256 checksums and no detached release signatures.

The artifacts are byte-reproducible from the tagged commit with the recorded toolchain: Xcode 27.2 (27B52), Swift 6.4.2, Maven 3.10.3 and Temurin 25.0.4. A different toolchain produces different bytes.
