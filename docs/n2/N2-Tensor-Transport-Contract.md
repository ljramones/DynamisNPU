# N2 tensor transport contract

Revision n2-2 (Addendum 2) · research status · applies to ABI 2 unchanged (no symbol, signature or ABI 2 key changed)

This document fixes what DynamisNPU promises about moving tensor bytes between Java and the provider (Apple Core AI) on the explicit-copy path. Its main concern is that the intended bytes reach the right named binding, with safe ownership and reproducible failure behaviour.

It makes no zero-copy claim. It makes no placement, performance or accelerator claim; observed placement stays `unknown`. It adds no second provider.

## 1. Support matrix, profile `dnpu-transport-1`

| Case | Status | Evidence |
|---|---|---|
| tiny-mlp `x` float32 [1,16,64] input, dense or strided caller view | **qualified** (CPU-only, real model) once the live N2 checks pass; offline transport proven on synthetic storage | `TransportProofTest` (tiny-mlp profile rows), `RealStorageTransportTest` (live) |
| tiny-mlp `y` float32 [1,16,32] output, heap Tensor or strided caller view | **qualified**, on the same terms | as above |
| tiny-mlp `top` int32 [1,16,1] output (Core AI keeps the reduced axis) | **qualified**, on the same terms | as above |
| float32 / int32, static shapes, rank 0–8, caller layouts that are dense, padded, transposed or offset | implemented and proven on synthetic Core AI storage; **implemented but unqualified** on real model assets beyond tiny-mlp | `TransportProofTest`, `LayoutRuleConsistencyTest`, `TensorViewTest` |
| Provider storage Core AI chose for a real model asset (observed layouts) | **observed and byte-exact**, CPU-only, live: tiny-mlp `x` dense [1024, 64, 1] element strides (4,096 bytes); `n2-aligned-v1` `x` [1,16,60] in rows padded to 64 elements (element strides [1024, 64, 1], storage 4,080 bytes for 3,840 payload bytes), exact through raw storage at reference offsets and through Core AI's element addressing, and `y = 2x + 1` exact. These are the only model-produced layouts observed | `RealStorageObservationTest` (live, L1) |
| Provider storage that is padded, transposed or permuted, allocated by the tests (synthetic layouts) | implemented and proven on real `NDArray` storage allocated with explicit strides through the test hooks; these layouts were not produced by a model, so they are **unqualified** as model-produced layouts | `TransportProofTest` native-stride rows |
| float16, bfloat16, int64, int16, int8, uint8, uint16, uint32, bool | **implemented but unqualified**. The same byte-level code path runs with no conversion. Only widths 1, 2, 4 and 8 are exercised by the layout tests. | `LayoutRuleConsistencyTest` widths 1/2/8 |
| Dynamic dimensions (descriptor `-1`) | **qualified on one real asset**, CPU-only, live: `n2-dynamic-v1` declares `x` [1, −1, 8]; actual shapes [1,5,8] and [1,3,8] were accepted, stored byte-exact (element strides [40, 8, 1] and [24, 8, 1]) and gave `y = 2x + 1` exactly with the output shape following the input; an actual extent of 0 was refused `SHAPE_MISMATCH` before the downcall (F2 closed). Other dynamic shapes and assets are **implemented but unqualified** | `RealStorageObservationTest` (live, L1), `BindingConsistencyTest` (dynamic rows, synthetic) |
| Empty tensors (a zero extent) | inputs: **explicitly rejected** (`SHAPE_MISMATCH`). Outputs: readable as a heap `Tensor`, **implemented but unqualified**. Into a `TensorView`: **explicitly rejected** (`SHAPE_MISMATCH`). | `RefusalMatrixTest`, `TensorViewTest` |
| Interleaved provider layouts | **explicitly rejected** (`UNSUPPORTED`, before allocation or read). Real asset, CPU-only, live: `n2-interleaved-v1` `x` [1,16,64] was refused `UNSUPPORTED` before any write ("uses an interleaved layout, which ABI 2 cannot fill"), so F7 is closed as a safe refusal, not as transport | `RealStorageObservationTest` (live, L1), `RefusalMatrixTest`, `BindingConsistencyTest` (synthetic) |
| Scalar types ABI 2 cannot name (scalar code 0) | **explicitly rejected** (`UNSUPPORTED`) | `RefusalMatrixTest`, `BindingConsistencyTest` |
| Non-native byte order, type conversion, broadcasting on write | **explicitly rejected** by construction: the contract carries native-order bytes and converts nothing | §2 |
| Borrowed asynchronous memory, shared Metal resources, persistent model state, zero-copy | **future** (N3 and later; outside N2) | — |

"Qualified" means demonstrated by deterministic byte proofs on the real path, with Core AI CPU-only for model calls. It conveys nothing about other compute units. The real-asset results above were observed in the live run of the reviewed candidate 7614f88049f3 (`n2p2-20261225T1604`) and are observed again by each candidate's own L1 stage; a candidate inherits none of them. *Observed* layouts are those Core AI chose for a model asset; *synthetic* layouts are those the tests asked Core AI to allocate. The two are reported separately and neither stands in for the other.

## 2. Binding contract

These are common-contract rules: provider-neutral, owned by the Java API.

| Property | Rule |
|---|---|
| Identity | (function name, binding name, direction). A name is resolved against the declared names of its direction before anything is staged and before any native call, on every route (`setInput` with a `Tensor` or a `TensorView`, `output`, `readOutput`, `run`). It matches only a declared name equal to it as a Java string: case-sensitive, never trimmed, normalized, replaced or truncated. A name the C ABI cannot carry unchanged is `INVALID_ARGUMENT`: one containing U+0000 (a C string ends there, so x followed by U+0000 and a suffix would otherwise reach `x`) or an unpaired surrogate (UTF-8 cannot encode it). Any other undeclared name, including one declared only in the other direction, is `NOT_FOUND`. In C, an incoming name that is not well-formed UTF-8 is `DNPU_ERR_INVALID_ARGUMENT`, and a declared name containing U+0000 is never returned shortened (`DNPU_ERR_UNSUPPORTED`). A model that declares one function name twice, or one value name twice in a direction, is refused `UNSUPPORTED` when it opens. See "Binding names" below. |
| Scalar type and width | `ScalarType` with a fixed byte width. `OTHER` has no width and is never transferable. |
| Byte order | The platform's native order (little-endian on arm64). Bytes are copied, never converted. |
| Rank and dimensions | Rank 0–8. Dimensions are non-negative longs. A bound input needs every dimension positive. |
| Byte strides | One per dimension, in **bytes**, non-negative, and a multiple of the element width wherever the extent exceeds 1. A dimension of extent 1 never moves the offset, so its stride is ignored. |
| Byte offset | Non-negative and a multiple of the element width. It locates element (0,…,0) from the start of the caller's segment. |
| Extent | `offset + width + Σ (extent_d − 1) × byteStride_d` over dimensions of extent above 1, with checked arithmetic, or 0 when the view has no elements. It must not exceed the segment's size. |
| Dense size | `elementCount × width`, computed and checked independently of the extent. |
| Per-transfer limit | A policy of N2: one transfer carries at most 2,147,483,639 bytes (2^31 − 9) of dense payload, the element count times the width. That is also the size of its one staging allocation. A larger transfer is `UNSUPPORTED`, checked by Java on every route (`Tensor` and `TensorView` inputs, view and heap reads of outputs): before any native call where the request fixes the size (both inputs, and a view read), and after the one descriptor call a heap read (`output(name)`) needs to learn the size, before anything is staged or read. See "Limits" below for what it is not. |
| Alignment | Element alignment relative to the segment (the offset and strides above). Absolute address alignment is not required: copies are byte-wise. A C caller's `int32`/`int64` out-pointers keep ABI 2's natural-alignment rule. |
| Access | A source is only read. A destination must be writable (not read-only), have every dimension positive, and pass the no-overlap proof (§3). A zero stride, or any overlap, is harmless in a source. |
| Ownership | Caller memory stays the caller's. The bridge owns its input `NDArray`s, and the runtime owns result `NDArray`s until the next completed run or session release. Every transfer is a copy. |
| Validity interval | Caller memory must be alive and accessible from the calling thread for the duration of the transfer call, and only then. Afterwards the caller may change or release it. Outputs copied out are valid indefinitely: they are caller memory or heap arrays. |

### Limits

The per-transfer limit is one of four separate limits; N2 sets only the first.

| Limit | Value | Set by | Applies to |
|---|---|---|---|
| Per-transfer limit (N2 policy) | 2,147,483,639 bytes | this library, `NpuSession.MAX_TRANSFER_BYTES` | the dense payload of one transfer, and so its staging allocation. Not the strided extent: a view whose extent exceeds it is accepted when its dense payload does not |
| JVM array limit | about 2^31 bytes, JVM-dependent | the JVM | a `Tensor`'s single heap array, and the heap array of `output(name)`. The policy value is `Integer.MAX_VALUE − 8`, the length the JDK's own collections treat as the largest safe array request; it was chosen so the heap and view routes share one bound, and it does not replace the JVM's own limit |
| Caller segment capacity | 64-bit | the caller's `MemorySegment` | the view's extent, which must fit in its segment. Not limited by the policy |
| Provider storage | provider-chosen, may exceed the payload (padding) | Core AI (`spec.allocate`) | reported per value as `native_storage_bytes`, and in total as `input_storage_bytes_allocated`; not bounded by the bridge |

The limit is a property of one transfer, applied to its dense payload only. Where it is checked depends on when the payload is known. For `setInput` (both routes) and `readOutput`, the request fixes the size, so the check precedes every native call. For `output(name)` the size comes from the output's descriptor, so one `dnpu_session_output_descriptor` call necessarily precedes the check; an oversized result is then refused before staging or `dnpu_session_read_output`, and is recorded as a refusal.

There is no aggregate session budget in N2: nothing bounds the sum of transfers, the number of inputs a session holds, or the bytes a run produces. Each transfer is checked alone, and a session holds one native array per input that has been set, plus the outputs of its last completed run. The C ABI applies only checked 64-bit arithmetic and the storage size. A later option for larger transfers through caller-owned native memory is therefore not closed off, and N2 does not widen anything towards it. `TransferLimitTest` checks the boundary below, at and above the limit without a large allocation (broadcast views over one byte, and destinations reinterpreted from a null segment that are never accessed). It also checks that an oversized input and destination fail `UNSUPPORTED` with no downcall and are recorded as refusals.

### Stride units

Core AI reports strides in elements. The bridge converts them to byte strides exactly once, with checked multiplication, in `Layout.plan` (`native/Sources/DynamisNPUBridge/Layout.swift`). Every later computation (the extent, the overlap proof and the copy walk) uses byte strides.

Values are labelled by unit: `elementStrides` and `native_strides_elements` are platform values, kept for reports; `byteStrides` and `native_strides_bytes` are the contract's. Java callers supply byte strides directly (`TensorView`), and no conversion happens on the Java side.

### Shapes

- **Scalar (rank 0):** one element; extent = offset + width.
- **Unit dimension:** its stride is ignored, and arbitrary values there are neither converted nor walked.
- **Empty:** a zero extent. A view is constructible, and its extent is 0. A bound input refuses it, and a written view refuses it.
- **Dynamic:** a descriptor dimension of `-1` is *unresolved*: it accepts any positive actual extent. An actual extent of 0 or below is an *invalid extent* (`SHAPE_MISMATCH`). The two are never confused: `-1` appears only in descriptors (`TensorSpec`), never in a view or a bound tensor.
- **Unsupported:** interleaved provider layouts, and types ABI 2 cannot name.

### Validation order (no session state is mutated by a refused call)

`NpuSession.setInput(name, TensorView)` runs these checks, in order, before any native call:

1. The name is well formed (no U+0000, no unpaired surrogate) and is exactly a declared input.
2. Its declared type is transferable.
3. The type matches.
4. The rank matches.
5. Every dimension is positive and matches a static one.
6. The view's memory is alive and accessible.

Construction of the view has already checked width, rank, strides, offset, alignment, overflow and extent.

The bridge then repeats the binding checks and checks:

- the byte count;
- the absence of interleaving;
- the provider storage layout (checked strides, extent within storage, no-overlap proof).

All of this happens before it writes.

`setInput(name, Tensor)` checks, before staging or any native call: rank at most 8, the per-transfer limit, then the name as above; the bridge checks type, shape and byte count. `output(name)` checks the name before any native call. `run` validates the complete request (every binding, malformed names before undeclared ones) before it writes any. `readOutput(name, TensorView)` checks the destination (writable, limit) and then the name before any native call. It checks type and shape against the output's descriptor before the read, and writes the destination only after a successful native copy. Lifecycle (closed, busy) is checked before all of these, as in N1.

### Typed failures: malformed versus unsupported-by-provider

| Code | Meaning | Side |
|---|---|---|
| `INVALID_ARGUMENT` | A malformed request: arithmetic overflow; a negative stride or offset; a misaligned offset or stride; a stride count that does not match the rank; a view beyond its memory; an overlapping, zero-stride or read-only destination; closed or foreign-thread memory; a byte count that disagrees with the shape; null data; a misaligned C pointer; a binding name containing U+0000 or an unpaired surrogate (Java), or one that is not well-formed UTF-8 (C) | common |
| `SHAPE_MISMATCH` | Rank above 8 or unequal; a dimension that is zero, negative or unequal to a static one | common |
| `TYPE_MISMATCH` | Scalar type differs from the binding's | common |
| `NOT_FOUND` | No binding of that exact name in that direction, or no output from a completed run | common |
| `BUFFER_TOO_SMALL` | A C destination capacity below the described byte count | common (C) |
| `BUSY` / `CLOSED` / `STATE` | Lifecycle, unchanged from N1 | common |
| `UNSUPPORTED` (library) | A transfer whose dense payload exceeds the per-transfer limit | common |
| `UNSUPPORTED` | The **provider** cannot represent or transfer it: an interleaved layout, a type ABI 2 cannot name, or a provider storage layout the bridge cannot prove safe | provider |

The same layout rule is applied at both boundaries. A malformed *caller* view is `INVALID_ARGUMENT`, while a *provider* storage layout that the same rule refuses is `UNSUPPORTED`. Overflow and shape errors carry one code on both sides. The shared table `src/test/resources/n2/layout-cases.tsv` pins every case on both sides.

### Binding names

Names cross the C ABI as NUL-terminated UTF-8, so the Java API resolves every name in Java first, against the function's declared names for the direction, before it stages a payload or makes any native call. Before the N2 corrections, `setInput(name, Tensor)`, `output(name)` and `readOutput(name, view)` passed the name to the bridge unresolved: FFM's string conversion copied an embedded U+0000, the bridge read the C string up to it, and a request for x followed by U+0000 and a suffix reached `x` while the ledger recorded the longer name (finding A). The rule now:

| Name | Outcome | Native calls |
|---|---|---|
| Contains U+0000 (start, middle or end) | `INVALID_ARGUMENT` | none |
| Contains an unpaired surrogate | `INVALID_ARGUMENT` | none |
| Well formed, not declared in this direction (suffix, case or normalization variant, padding, empty, a name of the other direction) | `NOT_FOUND` | none |
| Exactly a declared name of this direction, any valid Unicode | resolved | as for the route |

A refused name changes no binding, result generation or destination, and the ledger records one refusal under the name given and nothing else. It retains every distinct refused name for the session's life; that retention is unbounded, and bounding it is a follow-up (it does not affect what is moved). On the C side the bridge decodes an incoming function or value name strictly (`DNPU_ERR_INVALID_ARGUMENT` for ill-formed UTF-8, never a replacement character) and refuses to return a declared name that contains U+0000 (`DNPU_ERR_UNSUPPORTED`). Function selection was already exact in Java and stays so; importing a signature now refuses duplicate function names, and duplicate value names within a direction, as `UNSUPPORTED`. Evidence: `BindingIdentityTest` (every route × 24 name cases, and 7 function-name variants that open nothing), `FindingReproductionTest` (before and after), `bridge_selftest` (name decoding).

### A caller arena closed during a copy

A transfer copies between caller memory and staging in Java: one bulk step for a row-major view, otherwise one element per step in row-major element order. If another thread closes the caller's shared (or custom) arena during that copy, the copy stops at the next access with the JDK's exception and the transfer fails `INVALID_ARGUMENT`. A confined arena cannot be closed by another thread, and global and automatic arenas cannot be closed explicitly, so only shared and custom arenas are concerned.

- **Input (gather).** A failed gather is never followed by `dnpu_session_set_input`: the binding keeps its previous value and nothing reaches the bridge.
- **Output (scatter), finding B.** The destination is unchanged by every failure before its first write: a refused request, memory not usable at entry, a descriptor mismatch, a failure of the bridge. A close *during* the write cannot be undone: the elements written before the close stay written, as a prefix in row-major element order, and nothing is written after it. Before the corrections the `readOutput` documentation promised an unchanged destination on any failure, and the ledger counted no bytes for such a copy. The documentation now states the narrower guarantee above, and the ledger counts the prefix (`partialBytesCopied`, below). **This narrows the accepted contract and awaits Larry's decision** (see the delivery's contract decision B-1). The memory written is reachable afterwards only through another segment over it, such as one made by a restricted method (`MemorySegment.reinterpret`); memory a closed arena owned is freed. To recover, read the output again into valid memory: the result is unchanged until the next run.
- The caller's side of the contract is the validity interval of §2: the memory must stay valid until the transfer returns. Closing it earlier is outside the contract; the library stays memory-safe (the JDK performs no access after a close) and reports it as `INVALID_ARGUMENT`.

Evidence: `InterruptedCopyTest` stops a copy after exactly k elements with a test-only seam (`CopySeam`, empty in the library's JAR) and closes the arena from another thread, or fails the copy on still-live storage, for gather and scatter. It also has preclosed, completed-before-close and close-after-last controls. `FindingReproductionTest` races a real close against a 65,536-element transposed scatter 200 times and checks every prefix against the ledger.

On Temurin 25.0.4, closing a shared arena during another thread's access can also leave that thread's interrupt status set. A probe without this library saw it in 1 to 4 of 200 trials in the first N2 round. `ArenaCloseProbeTest` repeats such a probe in every build (200 trials, element-wise copies into a shared arena closed at random; evidence `n2c-jdk-arena-close-probe.tsv`) and records the exception, the interrupt status and whether the element being accessed was written before the exception, independently of this library. DynamisNPU neither sets nor clears that status (`InterruptedCopyTest` checks it, set and unset, around stopped copies), so a caller that closes arenas concurrently should expect it.

### What a direct C caller must guarantee

This is also stated in `dynamis_npu.h`.

- For `dnpu_session_set_input`: `data` points to `byte_count` readable bytes of contiguous row-major elements in native order, with any alignment.
- For `dnpu_session_read_output`: `destination` is writable for `capacity` bytes and overlaps no memory the call reads.
- For both calls:
  - every pointer stays valid and unchanged for the duration of the call;
  - `int32`/`int64`/`uint64` and handle pointers are naturally aligned.
- The bridge never retains caller memory past the call.

A low-level caller that composes set-input, submit and read sequences must serialize them per session (N1). After any failed set-input, it must set every input again before submitting (carryover 2, `LowLevelRebindTest`).

## 3. No-overlap proof for written layouts

The proof is conservative and stated in bytes. Take the dimensions of extent above 1 in increasing byte-stride order (ties by index). Each byte stride must reach past the last byte the smaller strides can address: `stride ≥ reach + width`, where `reach` accumulates `(extent − 1) × stride`. A zero stride on such a dimension fails it.

Dense, padded, transposed and permuted layouts pass. Some layouts with distinct offsets (for example [2,3] with element strides [3,2]) are refused, and this is intended. Java (`TensorView.requireNonOverlapping`) and the bridge (`Layout.requireNonOverlapping`) implement the same rule. `layout-cases.tsv` holds them together.

## 4. Independent stride proof (Addendum 2, item 2)

The production conversion turns element strides into byte strides once, in `Layout.plan` (Swift) and `TensorView` (Java). The proof never uses that code to decide what is correct.

- **Received input elements, before inference.** After `setInput` and before `submit`, a test hook returns the input's NDArray storage as raw bytes, along with the element strides Core AI reports for it. The test computes each element's byte offset from its coordinates in Java (`TransportFixtures.referenceOffsets`, `index × stride × width`) and compares the bytes it finds there with the caller's values. A second hook reads the same elements through Core AI's own element addressing (`NDArray.view(as:)` and its `scalarAt:` subscript), which takes coordinates and no strides. Bytes outside the elements must keep the native canary.
- **Output, separately.** A test hook makes the backend return an output whose native storage the test filled itself, with its own strides, padding and canaries. Java then reads it into views at independently computed offsets and into a heap `Tensor`; both must hold the reference bytes, and Java's canaries must be intact.
- **Coverage.** The cases cover asymmetric shapes (`[2,3,5]`, `[3,5]`), native padding (`[8,1]`, `[6,1]`), transposed and permuted storage, unit dimensions with arbitrary strides, Java offsets (8, 16) and padded Java rows. Corner values (signed zeros, infinities, subnormals, NaN payloads, integer extremes) are compared as bytes.
- **Deliberate stride-unit error.** The `stride-unit` planted fault makes the bridge use element strides as byte strides, on input and on output. The proof must detect it and report digests and the first mismatch, while the unfaulted control passes. On the Java side, element strides passed as byte strides are refused as misaligned (`RefusalMatrixTest`).
- **If an observer cannot run.** The raw-storage reading always runs. If Core AI's element addressing fails, or the rank is outside the observer's 1 to 4, that reading is written to the evidence as `UNVERIFIED` and is not counted as proof. The validator lists every `UNVERIFIED` line. A round trip is not part of the proof: it can be correct even when both directions are wrong in matching ways.

## 5. Movement ledger (Addendum 2, item 3)

Per binding, every allocation and copy this library and the bridge make, with its owner and its safe release point. Movement inside the runtime is opaque and recorded as unknown.

| Step | Owner | Operation | Direction | Bytes | Conversion | Allocation / release | Counted in |
|---|---|---|---|---|---|---|---|
| `Tensor.of(..)` | caller → library | clone of the caller's array | in | dense | none | heap, GC | (outside the session) |
| `setInput(Tensor)` staging | library | heap → confined arena | in | dense | none | arena, max(1, dense) bytes; released when the call returns | ledger INPUT/TENSOR |
| `setInput(TensorView)` gather | library | caller segment → confined arena, element-wise or one block | in | dense | none | as above | ledger INPUT/VIEW |
| `dnpu_session_set_input` | bridge | arena → bridge-owned `NDArray` (`Layout.copyIn`) | in | dense | none | `NDArray` of `native_storage_bytes`; held until replaced or session release | report `input_writes`, `input_bytes_copied`, `inputs.<n>.bytes_copied` |
| run | runtime | inputs → outputs | — | opaque | opaque | runtime-owned result `NDArray`s | not counted (opaque) |
| `dnpu_session_read_output` | bridge | result `NDArray` → caller/arena (`Layout.copyOut`) | out | dense | none | none | report `output_reads`, `output_bytes_copied`, `outputs.<n>.copies`/`bytes_copied`; `bytes_copied_from_replaced_results` |
| `output(name)` | library | arena → new heap array | out | dense | none | arena released at return; heap array (GC) | ledger OUTPUT/TENSOR (`heapBytesAllocated`) |
| `readOutput(TensorView)` scatter | library | arena → caller segment | out | dense | none | arena released at return | ledger OUTPUT/VIEW |

The Java ledger (`NpuSession.transferLedger()`) keeps, per binding, direction and route:

| Field | Meaning |
|---|---|
| `refused` | transfers refused before staging (Java checks, the limit, or an output's descriptor); nothing copied |
| `attempts`, `completed` | transfers that allocated staging, and those that finished; the difference is failures after staging |
| `logicalBytes` | the dense payload (elements × width; for a `Tensor`, its byte count) |
| `accessibleExtentBytes` | the caller-side bytes each attempt could address: a view's extent, or a heap array's length |
| `stagingBytesAllocated` | payload staging, max(1, payload) per attempt |
| `temporaryBytesAllocated` | every other byte requested from the call's arena: the name, the shape, the descriptor out-parameters. Counted by `CountingArena`; arena-internal padding is not observable |
| `javaBytesCopied` | bytes copied between Java-managed memory and staging by copy steps that completed, including those of a copy that then failed; for a completed transfer, its dense payload as before |
| `heapBytesAllocated` | new heap arrays for results |
| `bridgeBytesCopied` | the dense payload of the bridge's successful copies: an input it installed (committed), or an output it copied into staging. A failed gather adds nothing (no native call); a failed scatter follows a successful native read, so both counts advance |
| `partialBytesCopied` | the part of `javaBytesCopied` moved by copies that failed after they began; for an output view, the prefix left in the caller's memory. A lower bound: a failed bulk (row-major) step counts 0, and a strided copy may miss the one element whose access a concurrent close interrupted |
| `interruptedCopies` | copies that failed after they began |

The bridge report adds the native side. Per value it gives `native_storage_bytes`, `layout_extent_bytes`, `bytes_copied`, `copies` and `storage_owner`. Per session it gives `input_writes`, `input_bytes_copied`, `output_reads`, `output_bytes_copied` and `bytes_copied_from_replaced_results`, plus `input_storage_allocations`, `input_storage_bytes_allocated` and `input_storage_allocations_discarded`, which count every input array obtained from the provider, including one discarded after a refusal. The bridge allocates no other buffer on the copy paths.

| Allocation | Owner | Safe release point |
|---|---|---|
| staging and temporaries | library (confined arena) | when the transfer call returns, success or failure |
| caller view memory | caller | any time after `setInput` returns (the copy is complete); for a destination, the caller's own |
| result heap array | the returned `Tensor` | garbage collection |
| input `NDArray` | bridge | when the input is set again, or the session is released; immediately if the write is refused after allocation (counted as discarded) |
| output `NDArray` | runtime, held by the session | when the next run completes, or the session is released; a read already copying keeps its snapshot alive, and its copy is charged to `bytes_copied_from_replaced_results` |
| inside a run | runtime | unknown |

Failures and repeats: a Java refusal adds only `refused` and the temporaries already taken. A native refusal after staging adds an attempt and Java's copy, but no bridge copy. A copy stopped by a closed caller arena adds an attempt, the bytes its completed steps moved (to `javaBytesCopied` and `partialBytesCopied`) and one `interruptedCopies`; for an output it also adds the bridge's completed read. A refusal after the bridge obtained storage also counts as an allocation and a discard (planted in `LedgerLifetimeTest.aRefusalAfterNativeAllocationIsChargedAndDiscarded`). Every repeated read is a new copy, on both sides. `LedgerLifetimeTest`, `TransferLimitTest` and `RealStorageTransportTest` reconcile these fields against expectations computed in the tests themselves (extents by enumerating offsets, temporaries from the names and ranks).

Provider identity is not placement: none of these fields says where the runtime computed. What the runtime does with input arrays and between runs (copies, device transfers, caches) is unknown, and is reported as unknown. Unified memory proves neither shared identity nor zero-copy, and nothing here infers either.

## 6. Provider boundaries (Addendum 1)

N2 keeps Core AI as the sole production provider. It adds no provider SPI, registry, loader, second or mock provider, and no gate.

**Common contract (provider-neutral, Java):**

- `TensorView`: memory, type, shape, byte strides, byte offset, native order;
- `TransferLedger`: Java-side movements only;
- the binding rules in §2;
- the code taxonomy, where malformed is common;
- `NpuSession.setInput(String, TensorView)` and `readOutput(String, TensorView)`.

These types say nothing about NDArrays, Core AI strides, interleaving or compute units.

**Apple profile (provider-specific, native):**

- element-stride conversion and storage-layout planning (`Layout.swift`);
- refusal of interleaved `NDArray` layouts and of unnamed scalar types (`UNSUPPORTED`);
- `NDArray` allocation from descriptors (`CoreAIBackend.swift`);
- the report's `native_*` and `storage_owner` keys.

**Per gate:**

- **N2.1:** the common rules (§2) versus the Apple profile (Core AI element strides, `NDArray` storage, interleave).
- **N2.2:** the proof patterns use only the common contract. They are coordinate-coded values, independent reference offsets, byte detectors and canaries (`TransportFixtures`). The Core AI-specific observers are confined to test hooks.
- **N2.3:** malformed requests (`INVALID_ARGUMENT`, `SHAPE_MISMATCH`, `TYPE_MISMATCH`) are decided in common code. Unsupported-by-provider (`UNSUPPORTED`) is decided by the provider bridge.
- **N2.4:** provider identity is not placement, and zero-copy is never inferred (§5).

A strict request the provider cannot enforce fails before anything is submitted, in both directions:

- A compute policy Core AI cannot enforce is `POLICY_REFUSED` at load (N1).
- A layout or type the provider cannot transfer is `UNSUPPORTED` before any byte is written or read (N2).

### Apple-specific assumptions that remain, with the smallest migration

| Assumption | Location | Effect | Smallest migration |
|---|---|---|---|
| Per-value report keys are named after the Apple profile (`native_strides_elements`, `native_strides_bytes`, `storage_owner` values `bridge`/`runtime`) | `Bridge.swift` (`ValueRecord.json`) | A second provider would report under Core AI-shaped names | Define a provider-scoped key set (or a `provider_profile` key) before any second provider. Additive, with no ABI 2 change |
| Element strides are the provider's unit | `Layout.plan(elementStrides:)` | Correct only for providers that report element strides | The conversion is already isolated in one call. A byte-stride provider would pass `elementSize` 1 semantics through its own planner |
| Byte order is the platform's (little-endian arm64) | `TensorView.byteOrder()`, the header's memory section | A provider with a different device byte order would need conversion, which the contract excludes | Carry a byte order in the provider profile and refuse (`UNSUPPORTED`) when it differs. Never convert silently |
| The public `ComputePolicy` names one Apple unit (`REQUIRE_NEURAL_ENGINE`) | `ComputePolicy.java` (N1) | The name is provider-flavoured. Its semantics ("an accelerator only") are general | No rename (Addendum 1). A provider profile maps it to its own enforced restriction or refuses it, as Core AI does today |
| Interleaving is a Core AI layout concept | `CoreAIBackend.swift`, `Bridge.swift` interleave checks | It is refused, so it does not leak into the common contract | None needed |

### Paper exercise: a provider with a single-file model, explicit host-to-device transfer and accelerator-only enforcement

This is an architectural review. Nothing was built or tested for it.

| Concern | What carries over unchanged | What the new provider would own |
|---|---|---|
| Model artifact | `NpuRuntime.load(Path, ComputePolicy)` takes a path, and the bridge checks it is a file or directory (`CoreAIModelBackend.load`) | Accepting a single file is a provider check, and no common type names `.aimodel` |
| Input transfer | The `TensorView` validation and the dense staging gather (`NpuSession.setInput`) are unchanged | Its native set-input would copy staging → host buffer → device buffer (an explicit host-to-device transfer). That is two provider copies, to be reported as provider ledger rows the way `input_bytes_copied` is |
| Output transfer | `readOutput` destination checks, and the "write only after a successful copy" rule | Device → host → staging, reported likewise. The scatter is common |
| Layout | Byte strides, extent and the no-overlap rule (§2–3) are common | Its device layouts (tiling, alignment) would be its own profile, refused as `UNSUPPORTED` when it cannot copy them, never mapped onto Core AI's element strides |
| Policy | `ComputePolicy` stays a request. Refusal before any provider call is the common pattern (`PolicyTable`, `POLICY_REFUSED`) | Accelerator-only would be *enforceable* there, unlike Core AI (where only cpu-only is). Its policy table would mark it enforced. The report must still separate requested, permitted and observed |
| Ledger | `TransferLedger` (Java movements) and its separation from provider rows | Provider rows for the device copies. Neither set implies placement or zero-copy |
| Gaps found | The report's per-value keys are named `native_*` after the Apple profile. A second provider would need its own provider-scoped keys, or a common key set defined before N3. Nothing here forces a change now | — |

Sources: `TensorView.java`, `TransferLedger.java`, `NpuSession.java` (`setInput`, `readOutput`, `checkBinding`), `Layout.swift`, `Bridge.swift` (`dnpu_session_set_input`, `dnpu_session_read_output`), `CoreAIBackend.swift`, `Policy.swift`.

Tests: `LayoutRuleConsistencyTest`, `BindingConsistencyTest`, `RefusalMatrixTest`, `LedgerLifetimeTest`.

## 7. Gate map (roadmap §4; identifiers preserved)

| Gate | Code | Tests | Evidence (delivery) |
|---|---|---|---|
| N2.1 contract | `TensorView`, `NpuSession.checkBinding`, `NpuSession.MAX_TRANSFER_BYTES`, `Layout.plan` (byte strides, extent, offset rule), `BindingNames` and exact name resolution (corrections, A), this document | `TensorViewTest`, `LayoutRuleConsistencyTest`, `TransferLimitTest`, `BindingIdentityTest`, `bridge_selftest` (N2.1/N2.3 sections, shared cases, name decoding) | support matrix, contract, transfer-limit boundary, binding-name rule |
| N2.2 exact transport | `NpuSession.setInput/readOutput(TensorView)`, `Layout.copyIn/copyOut`, test hooks (`TransportHooks.swift`) | `TransportProofTest`, `RealStorageObservationTest`, `RealStorageTransportTest` (live) | byte proofs (independent readings, §4), fault controls |
| N2.3 refusal | Java checks, bridge checks, `UNSUPPORTED` taxonomy, malformed and undeclared names (corrections, A) | `RefusalMatrixTest`, `BindingConsistencyTest`, `LayoutRuleConsistencyTest`, `BindingIdentityTest`, `FindingReproductionTest`, N1 suites (lifecycle, close gaps, stress) | refusal matrix, binding-identity rows, before/after reproductions |
| N2.4 copies and lifetimes | `TransferLedger` (with the corrections' bridge, partial and interrupted fields), `CountingArena`, `TensorView.Moved`, `CopySeam`, report N2 keys | `LedgerLifetimeTest`, `TransferLimitTest`, `RealStorageTransportTest`, `InterruptedCopyTest`, `FindingReproductionTest`, `ArenaCloseProbeTest` | ledger reconciliation, lifetime results, interrupted-copy rows, contract decision B-1 |
