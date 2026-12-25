# N1 bridge: ABI 2 notes

Status: N1 candidate, revision 0.1. Applies to `native/include/dynamis_npu.h` ABI 2 and the Java runtime in `org.dynamisengine.npu`.
This note records the contracts N1 adds. It does not claim hardware acceleration or Neural Engine placement.

## 1. What changed from ABI 1

| Area | ABI 1 (N0) | ABI 2 (N1) |
|---|---|---|
| Status | Handle-returning calls returned NULL; Java inferred the code from message text | Every call returns a status. Handles come back through out-pointers. `dnpu_last_status()` is thread-local |
| Version | `dnpu_abi()` only, checked after every symbol was bound | `dnpu_abi()` is read before anything else is bound. Then `dnpu_negotiate(abi, required_features, …)` runs. Changed entry points were renamed: `dnpu_model_load` became `dnpu_model_open`, `dnpu_session_create` became `dnpu_session_open`, `dnpu_session_wait` became `dnpu_session_await`, and the count and name accessors became `dnpu_model_count_*` / `dnpu_model_get_*` |
| Handles | Raw object addresses in a set | Generation-tagged tokens (slot and generation). A stale handle is `STATE` even after its slot is reused |
| Release | Idempotent removal, but the model's session count fell on every call | Exactly one removal wins. The parent count falls only on that removal. Release is `BUSY` while a call holds a lease or a child is open |
| Input validation | Unchecked size product; interleave rejected after the array was filled | Checked arithmetic for every count, size and offset. Interleaved layouts are refused before allocation. The strided extent is checked against the allocation's real storage size before any write |
| Policies | 0–4, every one accepted | 0–4 accepted. `EXCLUDE_GPU` (5) and `REQUIRE_NEURAL_ENGINE` (6) are refused with `POLICY_REFUSED` before any Core AI call |
| Identity | None | `dnpu_runtime_info` reports the bridge's own image path. Java verifies the digest and that identity |

The new status codes are `DNPU_ERR_ABI_MISMATCH` (12) and `DNPU_ERR_POLICY_REFUSED` (13).
The feature bits, in `dnpu_negotiate`, are: status-on-every-call, generation-handles, call-leases, policy-refusal, checked-layout and library-identity (bits 0–5). Bit 63 marks a test-hook build.

## 2. Lifetime and concurrency (findings F1, F4)

### Native side (`HandleTable.swift`, `Bridge.swift`)

- **One lock owns all handle state:** slot, kind, generation, object, lease count, parent and child count.
- **Leases:**
  - Every exported call on a handle acquires a lease, runs, and relinquishes it.
  - The lease covers the whole call, including the blocking part of `dnpu_session_await` and session creation.
- **Removal:**
  - Removal is refused while leases or children exist.
  - A successful removal:
    1. runs the caller's check under the table lock (for a session: no unobserved run);
    2. decrements the parent once;
    3. bumps the generation;
    4. frees the slot.
  - The object is returned and dropped after the lock is released, so deinitializers never run under it.
- **Lock order** is table, then object (session) lock. No path takes the table lock while holding an object lock.
- **Session creation** holds a lease on the model. It registers the session and raises the model's child count in one step under the table lock, so a model cannot be released during creation.
- **Submitted runs:**
  - A run keeps its session object and input arrays alive until it completes.
  - The handle cannot be released before an await has observed completion.

### Java side (`HandleGuard`)

- **Operations:**
  - Each Java operation holds the guard's read lock and sees either the live handle or `CLOSED`.
  - No operation can reach a released handle.
- **`close()`:**
  - It tries the write lock without waiting. While any operation is in flight it throws `BUSY`, and the handle stays open. This matches the native rule.
  - Concurrent closes queue on a monitor that operations never take, so close stays idempotent: one releases and the others return normally.
  - The handle is cleared only when the native release succeeds.
- **Defense in depth:** the native rules hold independently, so a C caller, or Java code that bypassed the guard, still gets typed errors.

### Documented return semantics, preserved

- `close()` is idempotent.
- `NpuModel.close()` is `BUSY` while sessions are open.
- `NpuSession.close()` is `BUSY` while a run is unobserved.

N1 adds one case: `close()` is `BUSY` while another thread is inside a call on the same object, including a blocked `await()`.

## 3. Validation before any write (F2, F7)

`dnpu_session_set_input` checks, in order:

1. name;
2. transferable type;
3. type;
4. rank;
5. pointer alignment;
6. every dimension positive and equal to the declared one unless dynamic;
7. checked element count and byte count;
8. byte count equal;
9. non-null data;
10. not interleaved (from the descriptor).

Only then does it allocate. After allocating it checks that the array is not interleaved and plans the layout:

- the stride count;
- no negative strides;
- no zero stride on a written dimension of extent above 1;
- a checked maximum offset and extent.

Finally the copy checks the extent against the storage the array actually allocated (`mutableRawView().mutableBytes`), and bounds-checks each element.

An overflowing dynamic shape is `INVALID_ARGUMENT` with a message naming the overflow. The process continues.

## 4. Loading, negotiation and identity (F3, F11)

`NativeBridge` loads in this order. Each failure is typed and leaves the JVM usable.

1. **Platform:**
   - Requires macOS 27 or later on arm64, else `UNSUPPORTED_PLATFORM`.
   - Nothing native is touched, so the portable Java path has no Apple dependency.
2. **Location and digest:**
   - **Packaged library:** extracted into a new owner-only temporary directory. It is verified against `libdynamis_npu.dylib.sha256`, packaged beside it, and then made read-only.
   - **`dynamisnpu.native.library` override:** digested, and verified when `dynamisnpu.native.library.sha256` is set.
   - A mismatch or a missing packaged digest is `LIBRARY_REJECTED`, and the library is not opened.
3. **Version:**
   - `dnpu_abi()` is read first, so an ABI 1 or ABI 3 library is `ABI_MISMATCH`, not a binding failure.
   - `dnpu_negotiate` with the six required features follows. A missing feature is also `ABI_MISMATCH`.
4. **Identity:**
   - The image the library reports as itself (`dladdr`) must resolve to the file that was opened and digested.
   - The file must still digest the same after loading.
   - Otherwise the result is `LIBRARY_REJECTED`.
   - A test-hook build is refused unless `dynamisnpu.test-hooks.allowed=true`.
5. **Native access:**
   - `NativeBridge` is the only user of restricted methods.
   - A module-path consumer grants `--enable-native-access=org.dynamisengine.npu`. Granting it only to the consumer's own module is contained as `BRIDGE_UNAVAILABLE`.

Error codes map from the numeric status alone (`NpuException.Code.fromStatus`). Messages from `dnpu_error()` only add detail.
`NpuRuntime.unavailableReason()` reports why the bridge is unavailable. `NpuRuntime.libraryIdentity()` reports the verified path, digest, whether it was pinned, the ABI and the features.

## 5. Policies and placement

| Policy | Code | Enforced restriction | Fallback |
|---|---|---|---|
| default | 0 | none | yes |
| cpu-only | 1 | cpu-only | no |
| prefer-cpu, prefer-gpu, prefer-neural-engine | 2–4 | none: a preference | yes |
| exclude-gpu | 5 | refused (`POLICY_REFUSED`) | n/a |
| require-neural-engine | 6 | refused (`POLICY_REFUSED`) | n/a |

`PlacementRecord` keeps these fields apart:
- available units;
- the requested policy;
- the enforced restriction;
- whether fallback is permitted;
- the permitted units;
- the preferred unit;
- the specialization source;
- the planned placement;
- the observed placement.

Planned and observed placement are `"unknown"`, and `evidenceSource` is `"none"`. Core AI reports neither through its public API, and the runtime records no observation.
The record proposes no observation or attribution method (F8). Establishing one is outside N1.

**Source-incompatible changes to a pre-release API.** Version 0.1.0-SNAPSHOT has no consumers, and these changes were made deliberately in N1:
- `PlacementRecord` components were renamed: `requestedAllowedUnits` is now `permittedUnits`, `requestedPreferredUnit` is `preferredUnit`, and `observedExecution` (formerly `"not observed"`) is `observedPlacement` (now `"unknown"`).
- New components: `enforcedRestriction`, `fallbackPermitted`, `evidenceSource`.
- The model report keys `requested_allowed_kinds` and `requested_preferred_kind` became `permitted_kinds` and `preferred_kind`.

## 6. Threads and blocking (F6)

- **Blocking calls:**
  - `dnpu_model_open` runs Core AI's asynchronous load on a detached task and parks the calling thread on a semaphore until it completes.
  - A negative-timeout `dnpu_session_await` parks the same way. Session open loads the function synchronously.
- **Virtual threads:** a virtual thread in such a call pins its carrier for the call's duration, because native frames cannot unmount.
- **Swift concurrency:** these calls must not be made from a Swift concurrency executor thread.
- **Status:** documented here for N1. Measuring carrier use and choosing an asynchronous completion design is assigned to N5b.

Error messages are thread-local and are read immediately after the failing call, on the same thread. The numeric status is returned directly, so a message can at worst be missing detail. It cannot change the code.

## 7. Build and test targets

| Target | What it runs | Model calls |
|---|---|---|
| `mvn -Ddynamisnpu.model-calls=false verify` | Every untagged JUnit test, the `test-hooks` execution, `bridge_selftest`, `lifecycle_check`, `abi_check --offline` | None. Synthetic models only; Core AI device queries (`ComputeUnitKind.availableKinds`, `deviceArchitectureName`) and NDArray allocation are used |
| `mvn verify` (default) | The above, plus the tests tagged `model-call` and `abi_check <fixture>` | Yes: tiny-mlp loaded, specialized and run CPU-only |
| `-Ddynamisnpu.neural-engine=true` | `NeuralEngineTest` | Yes, with a Neural Engine preference. Run only under the host procedure |

- **Test-hook build:** `libdynamis_npu_testhooks.dylib` is built from the same sources with `-D DNPU_TEST_HOOKS`. It adds synthetic models and park points for deterministic races, and it is never packaged.
- **Bridge expected:** on Apple silicon macOS the build sets `dynamisnpu.bridge.expected=true`. A missing bridge then fails the bridge tests instead of skipping them (F10).

Private build locations are optional:

```sh
DNPU_SWIFT_SCRATCH=<dir>/swift-build DNPU_SWIFT_CACHE=<dir>/swiftpm DNPU_MODULE_CACHE=<dir>/modules \
    mvn -o -B -Ddynamisnpu.model-calls=false clean verify
```

`native/build.sh` also fails the build when the production library's exported `dnpu_` symbols differ from the header's functions.

## 8. Known limits

- **Native libraries are not bit-reproducible across build directories:** the Mach-O UUID and size differ. Each jar carries its own library's digest, so verification is per artifact. Signing and notarization are N8.
- **Core AI is linked strongly:** the library's minimum OS is 27.0, and the Java platform check reports older systems before loading. Weak linking with an `#available` capability check is N8.
- **Output layouts:** Core AI–produced output layouts are copied through the same checked planner. They are exercised only by model-call tests.
