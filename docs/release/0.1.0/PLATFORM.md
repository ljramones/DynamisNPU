# DynamisNPU 0.1.0 platform matrix

> **Status, 28 December 2026.** 0.1.0 is distributed through GitHub Releases. The rows below that mention Maven Central describe a possible later channel; 0.1.0 is not published there.

Every row names the kind of evidence behind it. **Tested** means exercised on this candidate's exact bytes. **Inferred** means expected from the binary's properties but not exercised. Nothing here is a guarantee.

| Dimension | Tested | Inferred, not tested | Unsupported |
|---|---|---|---|
| Hardware | Apple M4 Max (Mac16,5) | Other Apple silicon Macs that run macOS 27 | Intel Macs: the dylib is arm64 only, and the loader checks the platform |
| Operating system | macOS 27.0.1 (26A434) | Later macOS 27 releases | Earlier than macOS 27.0, the dylib's minimum (`LC_BUILD_VERSION minos 27.0`); Core AI is required |
| Architecture | arm64 | — | x86_64, Rosetta translation |
| JDK | Temurin 25.0.4+7 (arm64) | Other arm64 JDK 25 builds whose launcher allows non-Apple libraries. On this host, the Oracle JDK 25 and Zulu 25 launchers carry `com.apple.security.cs.disable-library-validation`. | JDK 24 and earlier: the module is compiled for release 25. JDK 26 and later are untested. |
| Launch flags | `--enable-native-access=org.dynamisengine.npu` on the module path | Class-path use with `--enable-native-access=ALL-UNNAMED` | Launch settings that deny restricted native access |
| Compute policy | CPU-only. Neural Engine preference: Core AI may use other devices, including the GPU, and the library cannot tell which device ran a given call. | — | Require Neural Engine and exclude GPU: both are refused before submission |
| Models | The fixture cells qualified in A3 (tiny MLP and FP16 SwiGLU, each run CPU-only and with Neural Engine preference) | Other single-function models with declared bindings | Stateful sessions and multi-function scheduling (out of scope for 0.1.0) |
| Build toolchain | Xcode 27.2 (27B52), Swift 6.4.2, macOS SDK 27.2, Maven 3.10.3, Temurin 25.0.4 | Another toolchain produces different bytes, so it is a different candidate | — |
| Delivery | Local installer (`install.sh`, `remove.sh`). Maven resolution into a fresh local repository from a file-based copy of the Central layout, offline. | Resolution from Maven Central, which uses the same layout | — |
| Native trust | Ad hoc linker signature, verified with `codesign --verify --strict`. A quarantine flag on a downloaded JAR does not reach the dylib the JVM extracts (observed on this host). | Gatekeeper is not consulted when the JVM loads the extracted, unquarantined library | Developer ID signing and notarization are not part of 0.1.0. Bundling in a hardened or notarized macOS application is unqualified. |

## Native signing limitation

DynamisNPU 0.1.0 was qualified for standalone Java use on the documented Mac configuration. Its embedded arm64 native library is ad hoc signed. Re-signing the library changes its bytes and invalidates the digest checked by the loader. Bundling it in a hardened or notarized macOS application remains unqualified. The quarantine test covered JAR extraction only. App signing, notarization and launch were not tested.

Follow-up: before support is expanded, evaluate Developer ID signing and end-to-end app packaging. Keep the loader's integrity check.

## Still needed beyond this machine

| Check | Why it is open | Needs |
|---|---|---|
| Download from Central on a clean Mac | Local resolution used a file-based copy of the layout | Publication, then a clean Mac |
| JAR downloaded by a browser, on a clean Mac | Quarantine propagation was observed only on this host | A clean Mac with a browser-downloaded copy |
| Other Apple silicon models and later macOS releases | Only one machine was tested | Access to that hardware |
| Developer ID signed or notarized dylib | Deferred by the owner for 0.1.0. Re-signing changes the runtime JAR. | The recorded follow-up, a Developer ID certificate and the full A3 requalification |
| Bundling in a hardened or notarized macOS application | App signing, notarization and launch were not tested | The recorded follow-up: an end-to-end app packaging test on a clean Mac |

Neural Engine qualification, performance, energy and general freedom from leaks are not claimed. N4b remains open.
