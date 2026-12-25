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

#ifdef __cplusplus
}
#endif

#endif /* DYNAMIS_NPU_TEST_HOOKS_H */
