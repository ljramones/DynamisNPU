/*
 * DynamisNPU native bridge: versioned C ABI over Apple Core AI.
 *
 * ABI 1 (N0 feasibility). Only scalars, NUL-terminated UTF-8 strings, raw
 * byte pointers and opaque handles cross this boundary; no structs do.
 *
 * Conventions
 *   - int-returning calls return DNPU_OK (0) or a DNPU_ERR_* code.
 *   - Handle-returning calls return NULL on failure.
 *   - After any failure, dnpu_error() holds a message for the calling thread.
 *     It stays valid until the next dnpu_* call on that thread.
 *   - Strings returned by dnpu_model_* accessors are owned by the model and
 *     stay valid until dnpu_model_release succeeds.
 *   - Every tensor transfer is an explicit copy of contiguous, row-major,
 *     native-endian bytes. The bridge never retains caller memory.
 *   - Handles are validated against a registry of live handles. A released
 *     handle is reported as DNPU_ERR_STATE rather than dereferenced, but
 *     callers must still not rely on that: addresses can be reused.
 */
#ifndef DYNAMIS_NPU_H
#define DYNAMIS_NPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DNPU_ABI_VERSION 1u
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
    DNPU_ERR_UNAVAILABLE = 11
};

/* Scalar types that ABI 1 can transfer. DNPU_SCALAR_OTHER is reported for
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
    DNPU_COMPUTE_PREFER_NEURAL_ENGINE = 4
};

enum {
    DNPU_VALUE_INPUT = 0,
    DNPU_VALUE_OUTPUT = 1,
    DNPU_VALUE_STATE = 2
};

typedef struct DNPUModel DNPUModel;
typedef struct DNPUSession DNPUSession;

uint32_t dnpu_abi(void);

/* Thread-local message for the last failed call on this thread, or "". */
const char *dnpu_error(void);

/* JSON reports. Each stores the report's byte length in *length and, when
 * capacity >= length, writes the report without a NUL terminator. When
 * capacity < length it writes nothing and returns DNPU_ERR_BUFFER_TOO_SMALL;
 * call again with a larger buffer. */
int dnpu_runtime_info(char *buffer, uint64_t capacity, uint64_t *length);

/* Load and specialize an .aimodel asset. NULL on failure. */
DNPUModel *dnpu_model_load(const char *path, int32_t compute_policy);
int dnpu_model_report(DNPUModel *model, char *buffer, uint64_t capacity, uint64_t *length);
int32_t dnpu_model_function_count(DNPUModel *model);
const char *dnpu_model_function_name(DNPUModel *model, int32_t index);
int32_t dnpu_model_value_count(DNPUModel *model, const char *function, int32_t value_kind);
const char *dnpu_model_value_name(DNPUModel *model, const char *function, int32_t value_kind, int32_t index);
/* Writes the scalar type and rank, and min(rank, max_rank) dimensions into
 * shape. A dynamic dimension is reported as -1. Image values are
 * DNPU_ERR_UNSUPPORTED in ABI 1. */
int dnpu_model_value_descriptor(DNPUModel *model, const char *function, int32_t value_kind,
                                const char *name, int32_t *scalar_type, int32_t *rank,
                                int64_t *shape, int32_t max_rank);
/* DNPU_ERR_BUSY while sessions created from the model are open. */
int dnpu_model_release(DNPUModel *model);

/* One loaded inference function with its own inputs and results. */
DNPUSession *dnpu_session_create(DNPUModel *model, const char *function);
/* Copies byte_count bytes. Type, rank, shape and byte count must match the
 * function's descriptor exactly. */
int dnpu_session_set_input(DNPUSession *session, const char *name, int32_t scalar_type,
                           int32_t rank, const int64_t *shape, const void *data,
                           uint64_t byte_count);
/* Starts one run. Every input must be set. DNPU_ERR_BUSY if a run is pending. */
int dnpu_session_submit(DNPUSession *session);
/* 1 completed, 0 timed out (still pending), -1 failed (see dnpu_error).
 * A negative timeout waits indefinitely. */
int dnpu_session_wait(DNPUSession *session, int64_t timeout_ms);
int dnpu_session_output_descriptor(DNPUSession *session, const char *name, int32_t *scalar_type,
                                   int32_t *rank, int64_t *shape, int32_t max_rank,
                                   uint64_t *byte_count);
/* Copies the output as contiguous row-major bytes. */
int dnpu_session_read_output(DNPUSession *session, const char *name, void *destination,
                             uint64_t capacity);
/* Per-value layout and copy record for the last completed run. */
int dnpu_session_report(DNPUSession *session, char *buffer, uint64_t capacity, uint64_t *length);
/* DNPU_ERR_BUSY while a submitted run has not been observed by
 * dnpu_session_wait. The handle stays valid in that case. */
int dnpu_session_release(DNPUSession *session);

#ifdef __cplusplus
}
#endif

#endif /* DYNAMIS_NPU_H */
