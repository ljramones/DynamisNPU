# DynamisNPU 0.1.0 release notes

**Status: published on GitHub Releases on 28 December 2026** (<https://github.com/ljramones/DynamisNPU/releases/tag/v0.1.0>). It is not published to Maven Central. This is the current text on `main`; the copy in the tagged source is the pre-publication candidate text.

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

The runtime JAR is built from the commit tagged `v0.1.0`. With the recorded toolchain, it is byte-reproducible from that commit. That toolchain is Xcode 27.2 (27B52), Swift 6.4.2, Maven 3.10.3 and Temurin 25.0.4. The SHA-256 of each file is published with the release, in `SHA256SUMS` and in the release text. A commit cannot record the digests of its own build. The GitHub release carries no detached release signatures; verify downloads with `SHA256SUMS`.

## Native code signing

DynamisNPU 0.1.0 was qualified for standalone Java use on the documented Mac configuration. Its embedded arm64 native library is ad hoc signed. Re-signing the library changes its bytes and invalidates the digest checked by the loader. Bundling it in a hardened or notarized macOS application remains unqualified. The quarantine test covered JAR extraction only. App signing, notarization and launch were not tested.

The library is not signed with a Developer ID and is not notarized. Version 0.1.0 keeps the ad hoc signature and the loader's embedded digest check.

Follow-up: before support is expanded, evaluate Developer ID signing and end-to-end packaging in a hardened, notarized macOS application. Keep the loader's integrity check.

## Known limitations

- Qualified only on the configuration above. Other Macs, macOS releases and JDK builds are untested.
- Qualified for standalone Java use only. Bundling in a hardened or notarized macOS application is unqualified (see Native code signing).
- No Neural Engine qualification, performance, latency, energy or general leak-freedom claims. N4b remains open.
- Receipts use schema `dynamisnpu.prediction/2`. Readers should preserve unknown schemas as opaque evidence.
- Interrupted output copies may modify part of the destination. Discard it or retry into a fresh view.
- No model is supplied. The example takes a user-supplied, licensed model.
- Distribution is through GitHub Releases only. A clean second Mac and a browser-downloaded copy remain untested.

## Removal

Quit the consuming JVM and remove the dependency. The library keeps no persistent cache. Each process removes its own extracted copy at normal exit, and operating-system and provider caches remain under their owners' control.
