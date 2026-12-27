# DynamisNPU 0.1.0 release notes

**Status: candidate. Not published.** Publication requires the release owner's explicit decision.

Maven coordinates: `org.dynamisengine:dynamis-npu:0.1.0`. License: Apache License 2.0 (see `LICENSE`). Copyright 2026 Cognitive Dynamics Inc. (see `NOTICE`).

## What it is

DynamisNPU gives Java 25 applications stateless access to Apple Core AI on the tested Apple silicon configuration. Applications can request CPU-only execution or express a preference for the Neural Engine. Under that preference Core AI may use other devices, including the GPU, and the library cannot identify the physical device used for an individual invocation. Requests that require the Neural Engine or exclude the GPU are refused before submission, because neither can be enforced.

The module is `org.dynamisengine.npu`. It exports the package `org.dynamisengine.npu`, requires only `java.base`, and has no Maven runtime dependencies. A Swift bridge (C ABI 2) is embedded as `native/macos-aarch64/libdynamis_npu.dylib`. The JVM extracts it into a private per-process temporary directory and checks its SHA-256 before loading.

## Requirements

- An Apple silicon Mac running macOS 27. Tested: Apple M4 Max, macOS 27.0.1.
- An arm64 JDK 25. Tested: Temurin 25.0.4.
- `--enable-native-access=org.dynamisengine.npu`.

See `PLATFORM.md` for tested, inferred and unsupported combinations.

## Artifacts

The release consists of `dynamis-npu-0.1.0.jar`, `-sources.jar`, `-javadoc.jar` and `dynamis-npu-0.1.0.pom`. Every JAR carries `META-INF/LICENSE` (Apache License 2.0) and `META-INF/NOTICE`. The runtime JAR embeds `native/macos-aarch64/libdynamis_npu.dylib` and the SHA-256 digest that the loader checks.

The runtime JAR is built from the commit tagged `v0.1.0` and is byte-reproducible from it. The SHA-256 of each file is published with the release in `identity.json` and `SHA256SUMS`. A commit cannot record the digests of its own build. Published files carry detached OpenPGP signatures (`.asc`); verify each one against the release key fingerprint below.

Release key fingerprint: *supplied by the release owner at publication.*

## Native code signing

The embedded dylib carries an ad hoc linker signature. It is not signed with a Developer ID and is not notarized. The JVM writes the extracted library itself, so the library carries no download quarantine, and the tested JDK launchers permit loading libraries from other developers. Signing the dylib differently would change its bytes and therefore the runtime JAR.

## Known limitations

- Qualified only on the configuration above. Other Macs, macOS releases and JDK builds are untested.
- No Neural Engine qualification, performance, latency, energy or general leak-freedom claims. N4b remains open.
- Receipts use schema `dynamisnpu.prediction/2`. Readers should preserve unknown schemas as opaque evidence.
- Interrupted output copies may modify part of the destination. Discard it or retry into a fresh view.
- No model is supplied. The example takes a user-supplied, licensed model.

## Removal

Quit the consuming JVM and remove the dependency. The library keeps no persistent cache. Each process removes its own extracted copy at normal exit, and operating-system and provider caches remain under their owners' control.
