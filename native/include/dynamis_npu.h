/*
 * DynamisNPU native bridge: versioned C ABI over Apple Core AI.
 *
 * ABI 2 (N1). Only scalars, NUL-terminated UTF-8 strings, raw byte pointers,
 * int64 arrays and opaque handles cross this boundary; no structs do, so
 * there are no structure sizes to negotiate. Pointer arguments to int32,
 * int64, uint64 and handle values must be naturally aligned; a misaligned
 * pointer is rejected with DNPU_ERR_INVALID_ARGUMENT before anything is
 * written through it.
 *
 * Version negotiation
 *   - dnpu_abi() returns the major version. It is the only call whose
 *     signature is guaranteed across major versions. A loader checks it before
 *     binding anything else, then calls dnpu_negotiate() with the feature bits
 *     it needs. ABI 1 symbols whose signatures changed were renamed, so an
 *     ABI 1 consumer fails at symbol binding rather than calling with the
 *     wrong arguments.
 *
 * Status codes
 *   - Every call that can fail returns DNPU_OK (0) or a DNPU_ERR_* code.
 *     Results are written through out-parameters. On failure, a handle
 *     out-parameter is set to NULL when it is itself valid.
 *   - dnpu_last_status() returns the status of this thread's last call;
 *     dnpu_error() holds its message. Both stay valid until the next dnpu_*
 *     call on that thread. dnpu_abi, dnpu_error and dnpu_last_status do not
 *     change them.
 *   - No Swift error, Objective-C exception or trap on caller input escapes
 *     through this boundary: failures become status codes.
 *
 * Handles
 *   - Handles are opaque tokens, not addresses. Each carries a slot index and
 *     a generation. A released handle stays invalid when its slot is reused,
 *     so a stale handle is reported as DNPU_ERR_STATE and is never resolved to
 *     a newer object. A handle of the wrong kind is DNPU_ERR_INVALID_ARGUMENT.
 *   - Generations never wrap, so no token is ever issued twice in a process.
 *     A slot released at its last generation is retired permanently. When
 *     every slot of the fixed table is live or retired, opening a model or
 *     session fails with DNPU_ERR_UNAVAILABLE.
 *   - Every call on a handle holds a lease on it for the call's duration,
 *     including a blocking dnpu_session_await. Release succeeds only when no
 *     lease is held, so a handle is never released under a running call.
 *   - Release is a single state transition under one lock. Exactly one of any
 *     number of concurrent releases of a handle returns DNPU_OK; the others
 *     return DNPU_ERR_STATE (already released) or DNPU_ERR_BUSY (in use).
 *     Only that successful removal decrements the parent model's session
 *     count, once.
 *   - dnpu_model_release returns DNPU_ERR_BUSY, leaving the model valid,
 *     while any session opened from it is open or any call on it is running.
 *     dnpu_session_release returns DNPU_ERR_BUSY, leaving the session valid,
 *     while a submitted run has not been observed by dnpu_session_await or
 *     another call on it is running.
 *   - Strings returned by model accessors are owned by the model and stay
 *     valid until dnpu_model_release succeeds. Do not release a model while
 *     another thread may still read such a string.
 *
 * Memory
 *   - Every tensor transfer is an explicit copy of contiguous, row-major,
 *     native-endian bytes. The bridge never retains caller memory past the
 *     call that receives it.
 *   - Inputs are validated completely before any byte is written: type, rank,
 *     shape, checked element and byte counts, the absence of an interleaved
 *     layout, the strided extent against the allocation's storage size, and
 *     that no two elements of the storage layout can share an offset.
 *   - That last check is a conservative proof: ignoring unit dimensions and
 *     taking dimensions in increasing stride order, each stride must exceed
 *     the largest offset the smaller strides reach. Dense, padded, transposed
 *     and permuted layouts pass. A layout it cannot prove, including some
 *     whose offsets are in fact distinct, is refused with
 *     DNPU_ERR_UNSUPPORTED and nothing is written. Output layouts are only
 *     read, so they need not pass it.
 *   - Stride units (N2). Core AI reports strides in elements. The bridge
 *     converts them to byte strides once, with checked arithmetic, and
 *     computes the extent as width + sum((extent - 1) * byte stride) over
 *     dimensions of extent above 1, and the dense size independently. The
 *     session report keeps the platform values as native_strides_elements and
 *     adds native_strides_bytes, native_byte_offset, layout_extent_bytes,
 *     native_storage_bytes, bytes_copied and storage_owner per value, and
 *     input_writes, input_bytes_copied, output_reads, output_bytes_copied,
 *     bytes_copied_from_replaced_results, input_storage_allocations,
 *     input_storage_bytes_allocated and input_storage_allocations_discarded
 *     per session. The last three count the NDArrays the bridge allocated for
 *     inputs, their storage bytes, and those it discarded because a write was
 *     refused after the allocation (nothing is copied into a discarded one).
 *     The added keys are informational; no ABI 2 key changed meaning.
 *   - A direct C caller must provide: a data pointer to byte_count readable
 *     bytes of contiguous row-major elements in the platform's byte order
 *     (any alignment; the bridge copies bytes) for dnpu_session_set_input; a
 *     destination of at least the described byte count, writable and not
 *     overlapping any memory the call reads, for dnpu_session_read_output;
 *     and memory that stays valid and unchanged for the duration of the call.
 *     The bridge reads or writes caller memory only during the call.
 *   - Names (N2 corrections). Function and value names are NUL-terminated
 *     UTF-8 and are compared byte for byte with the declared names:
 *     case-sensitive, never trimmed, normalized or repaired. An incoming name
 *     that is not well-formed UTF-8 (an invalid or truncated sequence, an
 *     overlong form or an encoded surrogate) is DNPU_ERR_INVALID_ARGUMENT; a
 *     well-formed name that is not declared for the requested kind is
 *     DNPU_ERR_NOT_FOUND. A C string ends at its first NUL, so a declared name
 *     that contains U+0000 could not be named exactly: the name getters
 *     (dnpu_model_get_function_name, dnpu_model_get_value_name) return
 *     DNPU_ERR_UNSUPPORTED for it instead of a shortened name. Paths are
 *     unaffected. The Java API refuses a name containing U+0000 or an unpaired
 *     surrogate before converting it.
 *
 * Placement
 *   - A compute policy is a request. Only cpu-only is enforceable on Core AI.
 *     A preference permits fallback to every other allowed kind. A request to
 *     exclude the GPU, or to require the Neural Engine, cannot be enforced and
 *     is refused with DNPU_ERR_POLICY_REFUSED before any Core AI call.
 *   - Reports separate the request, the kinds Core AI is permitted to use and
 *     the observed placement, which is "unknown": the bridge has no evidence.
 *
 * Threads
 *   - Every call is thread-safe and individually consistent: it never reads
 *     or writes a released handle, and each dnpu_session_read_output copies
 *     the bytes of exactly one result and is counted against that result
 *     (a copy finished after a newer result was published is reported as
 *     copies_of_replaced_results, never charged to the newer one).
 *   - A sequence of calls on one session is not atomic. Between
 *     dnpu_session_output_descriptor and dnpu_session_read_output, or between
 *     setting inputs and submitting, another thread may complete a run or
 *     replace an input on the same session. A caller that shares a session
 *     between threads must serialize each such sequence itself (one owner at
 *     a time), or the descriptor and the bytes may describe different
 *     results. The bridge cannot detect this across calls. Separate sessions
 *     need no coordination. The Java API serializes for its callers.
 *   - dnpu_model_open and a negative-timeout dnpu_session_await block the
 *     calling thread. Do not call them from a Swift concurrency executor
 *     thread.
 */
#ifndef DYNAMIS_NPU_H
#define DYNAMIS_NPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DNPU_ABI_VERSION 2u
#define DNPU_MAX_RANK 8

enum {
    DNPU_OK = 0,
    DNPU_ERR_INVALID_ARGUMENT = 1,
    DNPU_ERR_NOT_FOUND = 2,
    DNPU_ERR_UNSUPPORTED = 3,
    DNPU_ERR_TYPE_MISMATCH = 4,
    DNPU_ERR_SHAPE_MISMATCH = 5,
    DNPU_ERR_BUFFER_TOO_SMALL = 6,
    DNPU_ERR_BUSY = 7,
    DNPU_ERR_STATE = 8,
    DNPU_ERR_LOAD_FAILED = 9,
    DNPU_ERR_EXECUTION_FAILED = 10,
    DNPU_ERR_UNAVAILABLE = 11,
    /* New in ABI 2. */
    DNPU_ERR_ABI_MISMATCH = 12,
    DNPU_ERR_POLICY_REFUSED = 13
};

/* Feature bits reported by dnpu_negotiate. */
#define DNPU_FEATURE_STATUS_ON_EVERY_CALL (1ull << 0)
#define DNPU_FEATURE_GENERATION_HANDLES   (1ull << 1)
#define DNPU_FEATURE_CALL_LEASES          (1ull << 2)
#define DNPU_FEATURE_POLICY_REFUSAL       (1ull << 3)
#define DNPU_FEATURE_CHECKED_LAYOUT       (1ull << 4)
#define DNPU_FEATURE_LIBRARY_IDENTITY     (1ull << 5)
/* Set only by the test-hook build, which is never packaged. */
#define DNPU_FEATURE_TEST_HOOKS           (1ull << 63)

/* Scalar types that ABI 2 can transfer. DNPU_SCALAR_OTHER is reported for
 * values the bridge can describe but not transfer. */
enum {
    DNPU_SCALAR_OTHER = 0,
    DNPU_SCALAR_FLOAT32 = 1,
    DNPU_SCALAR_FLOAT16 = 2,
    DNPU_SCALAR_BFLOAT16 = 3,
    DNPU_SCALAR_INT32 = 4,
    DNPU_SCALAR_INT64 = 5,
    DNPU_SCALAR_INT16 = 6,
    DNPU_SCALAR_INT8 = 7,
    DNPU_SCALAR_UINT8 = 8,
    DNPU_SCALAR_UINT16 = 9,
    DNPU_SCALAR_UINT32 = 10,
    DNPU_SCALAR_BOOL = 11
};

/* Requested placement at specialization time. A request is not evidence of
 * where work actually ran. */
enum {
    DNPU_COMPUTE_DEFAULT = 0,
    DNPU_COMPUTE_CPU_ONLY = 1,
    DNPU_COMPUTE_PREFER_CPU = 2,
    DNPU_COMPUTE_PREFER_GPU = 3,
    DNPU_COMPUTE_PREFER_NEURAL_ENGINE = 4,
    /* Hard restrictions Core AI cannot enforce: always DNPU_ERR_POLICY_REFUSED. */
    DNPU_COMPUTE_EXCLUDE_GPU = 5,
    DNPU_COMPUTE_REQUIRE_NEURAL_ENGINE = 6
};

enum {
    DNPU_VALUE_INPUT = 0,
    DNPU_VALUE_OUTPUT = 1,
    DNPU_VALUE_STATE = 2
};

typedef struct DNPUModel DNPUModel;
typedef struct DNPUSession DNPUSession;

/* Major ABI version. Never fails. */
uint32_t dnpu_abi(void);

/* DNPU_OK when this library implements ABI abi_major and every bit of
 * required_features, else DNPU_ERR_ABI_MISMATCH. Writes the library's ABI and
 * feature bits through any non-NULL pointer either way. */
int dnpu_negotiate(uint32_t abi_major, uint64_t required_features, uint32_t *library_abi,
                   uint64_t *library_features);

/* Message for this thread's last dnpu_* call, or "". */
const char *dnpu_error(void);

/* Status of this thread's last dnpu_* call. */
int dnpu_last_status(void);

/* JSON reports. Each stores the report's byte length in *length and, when
 * capacity >= length, writes the report without a NUL terminator. When
 * capacity < length it writes nothing else and returns
 * DNPU_ERR_BUFFER_TOO_SMALL; call again with a larger buffer.
 * dnpu_runtime_info includes the ABI, feature names, the path of the loaded
 * library image and the policy table. */
int dnpu_runtime_info(char *buffer, uint64_t capacity, uint64_t *length);

/* Load and specialize an .aimodel asset. Policies are checked before any Core
 * AI call. */
int dnpu_model_open(const char *path, int32_t compute_policy, DNPUModel **out_model);
int dnpu_model_report(DNPUModel *model, char *buffer, uint64_t capacity, uint64_t *length);
int dnpu_model_count_functions(DNPUModel *model, int32_t *out_count);
int dnpu_model_get_function_name(DNPUModel *model, int32_t index, const char **out_name);
int dnpu_model_count_values(DNPUModel *model, const char *function, int32_t value_kind, int32_t *out_count);
int dnpu_model_get_value_name(DNPUModel *model, const char *function, int32_t value_kind, int32_t index,
                              const char **out_name);
/* Writes the scalar type and rank, and min(rank, max_rank) dimensions into
 * shape when shape is non-NULL. A dynamic dimension is reported as -1. Image
 * values are DNPU_ERR_UNSUPPORTED. */
int dnpu_model_value_descriptor(DNPUModel *model, const char *function, int32_t value_kind,
                                const char *name, int32_t *scalar_type, int32_t *rank,
                                int64_t *shape, int32_t max_rank);
/* DNPU_ERR_BUSY while sessions opened from the model are open or a call on
 * it is running. */
int dnpu_model_release(DNPUModel *model);

/* One loaded inference function with its own inputs and results. */
int dnpu_session_open(DNPUModel *model, const char *function, DNPUSession **out_session);
/* Copies byte_count bytes. Type, rank and shape must match the function's
 * descriptor; a dynamic dimension accepts any positive extent whose checked
 * byte count equals byte_count. */
int dnpu_session_set_input(DNPUSession *session, const char *name, int32_t scalar_type,
                           int32_t rank, const int64_t *shape, const void *data,
                           uint64_t byte_count);
/* Starts one run. Every input must be set. DNPU_ERR_BUSY if a run is pending. */
int dnpu_session_submit(DNPUSession *session);
/* Waits for the submitted run. A negative timeout waits indefinitely.
 *   DNPU_OK, *completed = 1: the run completed and its outputs are readable.
 *   DNPU_OK, *completed = 0: timed out; the run is still pending.
 *   DNPU_ERR_EXECUTION_FAILED, *completed = 1: the run finished and failed.
 *   DNPU_ERR_STATE: no run is pending. DNPU_ERR_BUSY: another thread waits. */
int dnpu_session_await(DNPUSession *session, int64_t timeout_ms, int32_t *completed);
int dnpu_session_output_descriptor(DNPUSession *session, const char *name, int32_t *scalar_type,
                                   int32_t *rank, int64_t *shape, int32_t max_rank,
                                   uint64_t *byte_count);
/* Copies the output as contiguous row-major bytes. */
int dnpu_session_read_output(DNPUSession *session, const char *name, void *destination,
                             uint64_t capacity);
/* Per-value layout and copy record for the last completed run. */
int dnpu_session_report(DNPUSession *session, char *buffer, uint64_t capacity, uint64_t *length);
/* DNPU_ERR_BUSY while a submitted run has not been observed by
 * dnpu_session_await or another call on the session is running. The handle
 * stays valid in that case. */
int dnpu_session_release(DNPUSession *session);

#ifdef __cplusplus
}
#endif

#endif /* DYNAMIS_NPU_H */
