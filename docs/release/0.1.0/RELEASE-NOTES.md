# DynamisNPU 0.1.0 release notes

**Status: candidate. Not published.** Publication requires the release owner's explicit decision.

Maven coordinates: `org.dynamisengine:dynamis-npu:0.1.0`. License: Apache License 2.0 (see `LICENSE`).

## What it is

DynamisNPU gives Java 25 applications stateless access to Apple Core AI on the tested Apple silicon configuration. Applications can request CPU-only execution or express a preference for the Neural Engine. Under that preference Core AI may use other devices, including the GPU, and the library cannot identify the physical device used for an individual invocation. Requests that require the Neural Engine or exclude the GPU are refused before submission, because neither can be enforced.

The module is `org.dynamisengine.npu`. It exports the package `org.dynamisengine.npu`, requires only `java.base`, and has no Maven runtime dependencies. A Swift bridge (C ABI 2) is embedded as `native/macos-aarch64/libdynamis_npu.dylib`. The JVM extracts it into a private per-process temporary directory and checks its SHA-256 before loading.

## Requirements

- An Apple silicon Mac running macOS 27. Tested: Apple M4 Max, macOS 27.0.1.
- An arm64 JDK 25. Tested: Temurin 25.0.4.
- `--enable-native-access=org.dynamisengine.npu`.

See `PLATFORM.md` for tested, inferred and unsupported combinations.

## Artifacts

| File | SHA-256 |
|---|---|
| `dynamis-npu-0.1.0.jar` | `bc79d7a0596242f025798335aec8cdd930f114610d500dd37afb857caf5982b2` |
| `dynamis-npu-0.1.0-sources.jar` | `059fc1d9be9afcf2bbd3c3c5b11a177ba21eef453895ba41fcb374bd6793c2f0` |
| `dynamis-npu-0.1.0-javadoc.jar` | `3ece09c9155a8acfd4b4c8a200da4ac1b4b482681b022373cc2e27f30187fd0e` |
| `dynamis-npu-0.1.0.pom` | `4962d0eea669f679348fc753557404e04deca305f26c9f551c82dfe286f00df6` |
| embedded `libdynamis_npu.dylib` | `b08cb133c1044ab2f534a68e5095e77ca6171a206d28a5835b3bafe53cd909cb` |

The runtime JAR is built from source commit `96fa84212039714c9166aef9f689fce6ed2d6483` and is byte-reproducible from it. Published files will carry detached OpenPGP signatures (`.asc`). Verify each signature against the release key fingerprint below.

Release key fingerprint: *to be supplied by the release owner at publication.*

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
