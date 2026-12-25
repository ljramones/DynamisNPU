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
    DNPU_TEST_HOOK_RUN_BEGIN = 3
};

enum {
    DNPU_TEST_FLAG_INTERLEAVED_INPUT = 1,
    DNPU_TEST_FLAG_FAIL_SESSION_OPEN = 2,
    DNPU_TEST_FLAG_FAIL_RUN = 4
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

#ifdef __cplusplus
}
#endif

#endif /* DYNAMIS_NPU_TEST_HOOKS_H */
