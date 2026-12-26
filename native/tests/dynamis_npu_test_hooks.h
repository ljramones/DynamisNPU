/*
 * Test-only entry points of libdynamis_npu_testhooks (built with
 * -D DNPU_TEST_HOOKS). The production library exports none of these.
 */
#ifndef DYNAMIS_NPU_TEST_HOOKS_H
#define DYNAMIS_NPU_TEST_HOOKS_H

#include "dynamis_npu.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    DNPU_TEST_HOOK_SESSION_OPEN_BEFORE_REGISTER = 1,
    DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE = 2,
    DNPU_TEST_HOOK_RUN_BEGIN = 3,
    /* dnpu_session_read_output: before it snapshots the result. */
    DNPU_TEST_HOOK_READ_OUTPUT_BEGIN = 4,
    /* dnpu_session_read_output: after the copy, before the copy is accounted. */
    DNPU_TEST_HOOK_READ_OUTPUT_BEFORE_ACCOUNT = 5
};

enum {
    DNPU_TEST_FLAG_INTERLEAVED_INPUT = 1,
    DNPU_TEST_FLAG_FAIL_SESSION_OPEN = 2,
    DNPU_TEST_FLAG_FAIL_RUN = 4,
    DNPU_TEST_FLAG_TWO_INPUTS = 8   /* inputs "x" and "w" of one shape; y = x + w */
};

/* A synthetic model: function "main" copies float32 input "x" of the given
 * declared shape (-1 = dynamic) to output "y". No Core AI model is loaded. */
int dnpu_test_model_open(int32_t rank, const int64_t *shape, int32_t flags, DNPUModel **out_model);
/* The next thread to reach the hook point parks there until released. */
int dnpu_test_arm(int32_t point);
/* DNPU_OK once a thread is parked at the point, DNPU_ERR_BUSY on timeout. */
int dnpu_test_await_parked(int32_t point, int64_t timeout_ms);
int dnpu_test_release(int32_t point);
/* Live handles and leases currently held, across all kinds. */
int dnpu_test_census(int64_t *live, int64_t *leases);
/* The model's open-session count as the handle table records it. */
int dnpu_test_session_count(DNPUModel *model, int32_t *count);

/* A synthetic model's input writes (allocations by dnpu_session_set_input) and backend runs so far. */
int dnpu_test_model_counters(DNPUModel *model, int64_t *writes, int64_t *runs);
/* Refuse the next dnpu_session_set_input of the named input of this synthetic model (DNPU_ERR_UNSUPPORTED), once. */
int dnpu_test_fail_next_input_write(DNPUModel *model, const char *name);
/* Raises the generation of every free slot, and of slots created later, to at
 * least generation_floor (generations only rise). A positive capacity caps
 * the number of slots, never below those that exist. */
int dnpu_test_handle_seed(uint32_t generation_floor, int64_t capacity);
/* Live handles, leases held, slots retired at their last generation, and all
 * slots ever created. */
int dnpu_test_handle_stats(int64_t *live, int64_t *leases, int64_t *retired, int64_t *slots);

/* ---- N2 transport hooks (TransportHooks.swift) ---- */

/* A transport model from a JSON spec:
 *   {"inputs":  [{"name": "a", "type": 1, "shape": [2, 3], "strides": [1, 2], "interleave": [d, f]}],
 *    "outputs": [{"name": "b", "type": 1, "shape": [2, 3], "from": "a", "strides": [4, 1]}]}
 * "strides" (element strides of the NDArray allocated for a static shape) and "interleave" are optional.
 * Type -1 declares a type ABI 2 cannot transfer. Input storage is filled with 0xA5 before the bridge
 * writes. An output is copied from its "from" input, or taken from an injection. */
int dnpu_test_transport_model_open(const char *spec_json, DNPUModel **out_model);
int dnpu_test_transport_counters(DNPUModel *model, int64_t *writes, int64_t *runs);
/* The next run returns, for output name, an NDArray of the given scalar code, shape, element strides
 * (NULL: default) and interleave (factor 0: none) whose storage begins with the given raw bytes. */
int dnpu_test_inject_output(DNPUModel *model, const char *name, int32_t scalar_type, int32_t rank,
                            const int64_t *shape, const int64_t *element_strides,
                            int32_t interleave_dimension, int32_t interleave_factor,
                            const void *bytes, uint64_t byte_count);
/* Element strides and storage size of the NDArray those arguments would allocate. */
int dnpu_test_array_layout(int32_t scalar_type, int32_t rank, const int64_t *shape, const int64_t *element_strides,
                           int64_t *out_element_strides, uint64_t *storage_bytes);
/* The next run exchanges outputs a and b (output binding fault). */
int dnpu_test_swap_next_outputs(DNPUModel *model, const char *a, const char *b);
/* Raw storage of a session's current input NDArray, with its element strides, rank and interleaving. */
int dnpu_test_input_storage(DNPUSession *session, const char *name, void *buffer, uint64_t capacity,
                            uint64_t *storage_bytes, int64_t *element_strides, int32_t max_rank,
                            int32_t *rank, int32_t *interleaved);
/* The same input read through Core AI's own element addressing, as dense row-major bytes (rank 1-4). */
int dnpu_test_input_logical(DNPUSession *session, const char *name, void *buffer, uint64_t capacity,
                            uint64_t *written);

enum {
    DNPU_TEST_FAULT_AXIS = 1,
    DNPU_TEST_FAULT_BINDING = 2,
    DNPU_TEST_FAULT_STRIDE_UNIT = 3,
    DNPU_TEST_FAULT_BYTE_ORDER = 4,
    DNPU_TEST_FAULT_OFFSET = 5,
    DNPU_TEST_FAULT_TRUNCATION = 6,
    /* Input only: the next set_input obtains its storage, is refused (INVALID_ARGUMENT) and discards it. */
    DNPU_TEST_FAULT_REFUSE_AFTER_ALLOCATION = 7
};
enum { DNPU_TEST_FAULT_INPUT = 0, DNPU_TEST_FAULT_OUTPUT = 1 };
/* A one-shot fault on the next transfer of the named binding (see TransportHooks.swift). */
int dnpu_test_plant_fault(int32_t kind, int32_t direction, const char *name, const char *other);
int dnpu_test_clear_faults(int32_t *remaining);

#ifdef __cplusplus
}
#endif

#endif /* DYNAMIS_NPU_TEST_HOOKS_H */
