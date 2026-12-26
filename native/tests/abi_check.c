/*
 * ABI check: drives libdynamis_npu through dynamis_npu.h alone, so the
 * header's constants and prototypes are checked against the built library.
 *
 *   abi_check --offline        entry points that load no model: version,
 *                              negotiation, runtime facts, policy refusal,
 *                              argument and handle validation
 *   abi_check <fixture-dir>    the offline section, then the tiny-mlp
 *                              fixture under the CPU-only policy (model load,
 *                              specialization and inference: a model call)
 *
 * Prints one line per expectation. Exits nonzero if any failed.
 */
#include "dynamis_npu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
static int passed = 0;

#define EXPECT(cond, ...)                                                       \
    do {                                                                        \
        if (cond) {                                                             \
            passed++;                                                           \
            printf("ok - ");                                                    \
            printf(__VA_ARGS__);                                                \
            printf("\n");                                                       \
        } else {                                                                \
            failures++;                                                         \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                         \
            printf(__VA_ARGS__);                                                \
            printf(" [status %d: %s]\n", dnpu_last_status(), dnpu_error());     \
        }                                                                       \
        fflush(stdout);                                                         \
    } while (0)

static void *read_file(const char *dir, const char *name, size_t *size) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *data = malloc(*size);
    if (data && fread(data, 1, *size, f) != *size) {
        free(data);
        data = NULL;
    }
    fclose(f);
    return data;
}

static const uint64_t N1_FEATURES = DNPU_FEATURE_STATUS_ON_EVERY_CALL | DNPU_FEATURE_GENERATION_HANDLES
                                    | DNPU_FEATURE_CALL_LEASES | DNPU_FEATURE_POLICY_REFUSAL
                                    | DNPU_FEATURE_CHECKED_LAYOUT | DNPU_FEATURE_LIBRARY_IDENTITY;

static void offline(void) {
    uint32_t abi = 0;
    uint64_t features = 0;
    EXPECT(dnpu_abi() == DNPU_ABI_VERSION, "abi %u == %u", dnpu_abi(), DNPU_ABI_VERSION);
    EXPECT(dnpu_negotiate(DNPU_ABI_VERSION, N1_FEATURES, &abi, &features) == DNPU_OK && abi == DNPU_ABI_VERSION
               && (features & N1_FEATURES) == N1_FEATURES,
           "negotiate ABI %u with every N1 feature (features 0x%llx)", DNPU_ABI_VERSION, (unsigned long long)features);
    EXPECT((features & DNPU_FEATURE_TEST_HOOKS) == 0, "production library has no test hooks");
    EXPECT(dnpu_negotiate(1, 0, &abi, &features) == DNPU_ERR_ABI_MISMATCH && abi == DNPU_ABI_VERSION,
           "ABI 1 caller refused with ABI_MISMATCH; library ABI reported");
    EXPECT(dnpu_last_status() == DNPU_ERR_ABI_MISMATCH && strlen(dnpu_error()) > 0, "last status and message set");
    EXPECT(dnpu_negotiate(DNPU_ABI_VERSION + 1, 0, NULL, NULL) == DNPU_ERR_ABI_MISMATCH, "newer ABI refused");
    EXPECT(dnpu_negotiate(DNPU_ABI_VERSION, 1ull << 40, NULL, NULL) == DNPU_ERR_ABI_MISMATCH, "unknown feature refused");
    EXPECT(dnpu_negotiate(DNPU_ABI_VERSION, 0, NULL, NULL) == DNPU_OK && dnpu_last_status() == DNPU_OK
               && strlen(dnpu_error()) == 0,
           "success clears status and message");

    uint64_t length = 0;
    EXPECT(dnpu_runtime_info(NULL, 0, &length) == DNPU_ERR_BUFFER_TOO_SMALL && length > 0, "runtime_info sizing");
    char *info = calloc(1, length + 1);
    EXPECT(dnpu_runtime_info(info, length, &length) == DNPU_OK, "runtime_info");
    EXPECT(strstr(info, "available_compute_unit_kinds") != NULL && strstr(info, "library_path") != NULL
               && strstr(info, "\"abi\":2") != NULL,
           "runtime_info carries ABI, library path and compute unit kinds");
    printf("runtime_info: %s\n", info);
    free(info);
    char tiny[4];
    EXPECT(dnpu_runtime_info(tiny, sizeof tiny, &length) == DNPU_ERR_BUFFER_TOO_SMALL, "short buffer refused");
    EXPECT(dnpu_runtime_info(NULL, 0, NULL) == DNPU_ERR_INVALID_ARGUMENT, "null length pointer");

    DNPUModel *model = (DNPUModel *)0x1;
    EXPECT(dnpu_model_open("/nonexistent/model.aimodel", DNPU_COMPUTE_EXCLUDE_GPU, &model) == DNPU_ERR_POLICY_REFUSED
               && model == NULL,
           "exclude-gpu refused before load: %s", dnpu_error());
    EXPECT(dnpu_model_open("/nonexistent/model.aimodel", DNPU_COMPUTE_REQUIRE_NEURAL_ENGINE, &model)
               == DNPU_ERR_POLICY_REFUSED,
           "require-neural-engine refused before load");
    EXPECT(dnpu_model_open("/nonexistent/model.aimodel", 99, &model) == DNPU_ERR_INVALID_ARGUMENT, "unknown policy");
    EXPECT(dnpu_model_open("/nonexistent/model.aimodel", DNPU_COMPUTE_CPU_ONLY, &model) == DNPU_ERR_LOAD_FAILED
               && model == NULL,
           "missing asset is LOAD_FAILED");
    EXPECT(dnpu_model_open(NULL, DNPU_COMPUTE_CPU_ONLY, &model) == DNPU_ERR_INVALID_ARGUMENT, "null path");
    EXPECT(dnpu_model_open("/nonexistent/model.aimodel", DNPU_COMPUTE_CPU_ONLY, NULL) == DNPU_ERR_INVALID_ARGUMENT,
           "null out-pointer");

    int32_t count = 0;
    const char *name = NULL;
    EXPECT(dnpu_model_count_functions(NULL, &count) == DNPU_ERR_INVALID_ARGUMENT, "null model handle");
    EXPECT(dnpu_model_count_functions((DNPUModel *)(uintptr_t)0x5000000001ull, &count) == DNPU_ERR_STATE,
           "forged model handle is STATE");
    EXPECT(dnpu_model_get_function_name((DNPUModel *)(uintptr_t)0x5000000001ull, 0, &name) == DNPU_ERR_STATE
               && name == NULL,
           "forged handle: name out-pointer cleared");
    EXPECT(dnpu_model_release((DNPUModel *)(uintptr_t)0x5000000001ull) == DNPU_ERR_STATE, "forged model release");
    EXPECT(dnpu_session_release((DNPUSession *)(uintptr_t)0x5000000001ull) == DNPU_ERR_STATE, "forged session release");
    int32_t completed = 7;
    EXPECT(dnpu_session_await((DNPUSession *)(uintptr_t)0x5000000001ull, 0, &completed) == DNPU_ERR_STATE
               && completed == 0,
           "forged session await");
}

static void with_fixture(const char *fixture) {
    char asset[4096];
    snprintf(asset, sizeof asset, "%s/tiny-mlp.aimodel", fixture);

    DNPUModel *model = NULL;
    EXPECT(dnpu_model_open(asset, DNPU_COMPUTE_CPU_ONLY, &model) == DNPU_OK && model != NULL, "load fixture");
    if (!model) return;
    EXPECT(strlen(dnpu_error()) == 0, "error cleared after success");

    int32_t count = -1;
    const char *name = NULL;
    EXPECT(dnpu_model_count_functions(model, &count) == DNPU_OK && count == 1, "function count");
    EXPECT(dnpu_model_get_function_name(model, 0, &name) == DNPU_OK && strcmp(name, "main") == 0, "function name");
    EXPECT(dnpu_model_get_function_name(model, 5, &name) == DNPU_ERR_INVALID_ARGUMENT && name == NULL,
           "function index out of range");
    EXPECT(dnpu_model_count_values(model, "main", DNPU_VALUE_INPUT, &count) == DNPU_OK && count == 1, "input count");
    EXPECT(dnpu_model_count_values(model, "main", DNPU_VALUE_OUTPUT, &count) == DNPU_OK && count == 2, "output count");
    EXPECT(dnpu_model_count_values(model, "main", DNPU_VALUE_STATE, &count) == DNPU_OK && count == 0, "state count");
    EXPECT(dnpu_model_count_values(model, "nope", DNPU_VALUE_INPUT, &count) == DNPU_ERR_NOT_FOUND && count == -1,
           "unknown function");

    int32_t type = -1, rank = -1;
    int64_t shape[DNPU_MAX_RANK] = {0};
    EXPECT(dnpu_model_value_descriptor(model, "main", DNPU_VALUE_INPUT, "x", &type, &rank, shape, DNPU_MAX_RANK) == DNPU_OK
               && type == DNPU_SCALAR_FLOAT32 && rank == 3 && shape[0] == 1 && shape[1] == 16 && shape[2] == 64,
           "input descriptor type=%d rank=%d", type, rank);
    EXPECT(dnpu_model_value_descriptor(model, "main", DNPU_VALUE_OUTPUT, "top", &type, &rank, shape, DNPU_MAX_RANK) == DNPU_OK
               && type == DNPU_SCALAR_INT32 && rank == 3,
           "output descriptor type=%d rank=%d", type, rank);

    DNPUSession *session = NULL, *none = (DNPUSession *)0x1;
    EXPECT(dnpu_session_open(model, "main", &session) == DNPU_OK && session != NULL, "session open");
    EXPECT(dnpu_session_open(model, "nope", &none) == DNPU_ERR_NOT_FOUND && none == NULL, "session for unknown function");
    EXPECT(dnpu_model_release(model) == DNPU_ERR_BUSY, "model release with open session");
    EXPECT(dnpu_session_release((DNPUSession *)model) == DNPU_ERR_INVALID_ARGUMENT, "model handle passed as session");

    size_t x_size = 0;
    void *x = read_file(fixture, "x.f32", &x_size);
    EXPECT(x != NULL && x_size == 4096, "read x.f32");
    int64_t x_shape[3] = {1, 16, 64};
    int64_t bad_shape[3] = {1, 8, 128};

    EXPECT(dnpu_session_submit(session) == DNPU_ERR_STATE, "submit without inputs");
    EXPECT(dnpu_session_set_input(session, "x", DNPU_SCALAR_INT32, 3, x_shape, x, x_size) == DNPU_ERR_TYPE_MISMATCH, "type mismatch");
    EXPECT(dnpu_session_set_input(session, "x", DNPU_SCALAR_FLOAT32, 2, x_shape, x, x_size) == DNPU_ERR_SHAPE_MISMATCH, "rank mismatch");
    EXPECT(dnpu_session_set_input(session, "x", DNPU_SCALAR_FLOAT32, 3, bad_shape, x, x_size) == DNPU_ERR_SHAPE_MISMATCH, "shape mismatch");
    EXPECT(dnpu_session_set_input(session, "x", DNPU_SCALAR_FLOAT32, 3, x_shape, x, x_size - 4) == DNPU_ERR_INVALID_ARGUMENT, "byte count");
    EXPECT(dnpu_session_set_input(session, "nope", DNPU_SCALAR_FLOAT32, 3, x_shape, x, x_size) == DNPU_ERR_NOT_FOUND, "unknown input");
    EXPECT(dnpu_session_set_input(session, "x", DNPU_SCALAR_FLOAT32, 3, x_shape, x, x_size) == DNPU_OK, "set input");

    int32_t completed = -1;
    EXPECT(dnpu_session_await(session, 0, &completed) == DNPU_ERR_STATE, "await with nothing pending");
    EXPECT(dnpu_session_submit(session) == DNPU_OK, "submit");
    EXPECT(dnpu_session_submit(session) == DNPU_ERR_BUSY, "double submit");
    EXPECT(dnpu_session_release(session) == DNPU_ERR_BUSY, "release while pending");
    EXPECT(dnpu_session_await(session, -1, &completed) == DNPU_OK && completed == 1, "await");

    uint64_t bytes = 0;
    EXPECT(dnpu_session_output_descriptor(session, "y", &type, &rank, shape, DNPU_MAX_RANK, &bytes) == DNPU_OK
               && type == DNPU_SCALAR_FLOAT32 && rank == 3 && bytes == 2048,
           "y descriptor bytes=%llu", (unsigned long long)bytes);
    float y[512];
    EXPECT(dnpu_session_read_output(session, "y", y, 16) == DNPU_ERR_BUFFER_TOO_SMALL, "small output buffer");
    EXPECT(dnpu_session_read_output(session, "y", y, sizeof y) == DNPU_OK, "read y");

    size_t ref_size = 0;
    double *ref = read_file(fixture, "y.reference.f64", &ref_size);
    double worst = 0;
    for (int i = 0; ref && i < 512; i++) {
        double d = (double)y[i] - ref[i];
        if (d < 0) d = -d;
        if (d > worst) worst = d;
    }
    EXPECT(ref != NULL && worst < 1e-4, "y vs float64 reference: max abs %g", worst);

    uint64_t length = 0;
    EXPECT(dnpu_session_report(session, NULL, 0, &length) == DNPU_ERR_BUFFER_TOO_SMALL, "report sizing");
    char *report = calloc(1, length + 1);
    EXPECT(dnpu_session_report(session, report, length, &length) == DNPU_OK, "report");
    printf("session report: %s\n", report);
    free(report);

    EXPECT(dnpu_session_release(session) == DNPU_OK, "session release");
    EXPECT(dnpu_session_release(session) == DNPU_ERR_STATE, "double session release");
    EXPECT(dnpu_model_release(model) == DNPU_OK, "model release");
    EXPECT(dnpu_model_count_functions(model, &count) == DNPU_ERR_STATE, "use after release");

    for (int i = 0; i < 50; i++) {
        DNPUModel *m = NULL;
        DNPUSession *s = NULL;
        int ok = dnpu_model_open(asset, DNPU_COMPUTE_CPU_ONLY, &m) == DNPU_OK
                 && dnpu_session_open(m, "main", &s) == DNPU_OK
                 && dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 3, x_shape, x, x_size) == DNPU_OK
                 && dnpu_session_submit(s) == DNPU_OK && dnpu_session_await(s, -1, &completed) == DNPU_OK
                 && completed == 1 && dnpu_session_release(s) == DNPU_OK && dnpu_model_release(m) == DNPU_OK;
        if (!ok) {
            EXPECT(ok, "lifecycle iteration %d", i);
            break;
        }
        if (i == 49) EXPECT(ok, "50 load/run/release iterations");
    }

    free(x);
    free(ref);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: abi_check --offline | abi_check <fixture-dir>\n");
        return 2;
    }
    printf("# abi_check: %s\n", strcmp(argv[1], "--offline") == 0 ? "offline (no model is loaded)"
                                                                     : "offline section, then fixture (model calls)");
    offline();
    if (strcmp(argv[1], "--offline") != 0) with_fixture(argv[1]);
    printf("# abi_check: %d passed, %d failed\n", passed, failures);
    return failures == 0 ? 0 : 1;
}
