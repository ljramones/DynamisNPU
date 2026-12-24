/*
 * ABI check: drives libdynamis_npu through dynamis_npu.h alone, so the
 * header's constants and prototypes are checked against the built library.
 *
 *   abi_check <fixture-dir>
 *
 * Uses the CPU-only policy. Exits nonzero on the first failed expectation.
 */
#include "dynamis_npu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define EXPECT(cond, ...)                                              \
    do {                                                               \
        if (!(cond)) {                                                 \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);      \
            fprintf(stderr, __VA_ARGS__);                              \
            fprintf(stderr, " [dnpu_error: %s]\n", dnpu_error());     \
            failures++;                                                \
        }                                                              \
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

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: abi_check <fixture-dir>\n");
        return 2;
    }
    const char *fixture = argv[1];
    char asset[4096];
    snprintf(asset, sizeof asset, "%s/tiny-mlp.aimodel", fixture);

    EXPECT(dnpu_abi() == DNPU_ABI_VERSION, "abi %u != %u", dnpu_abi(), DNPU_ABI_VERSION);

    uint64_t length = 0;
    EXPECT(dnpu_runtime_info(NULL, 0, &length) == DNPU_ERR_BUFFER_TOO_SMALL && length > 0, "runtime_info sizing");
    char *info = calloc(1, length + 1);
    EXPECT(dnpu_runtime_info(info, length, &length) == DNPU_OK, "runtime_info");
    EXPECT(strstr(info, "available_compute_unit_kinds") != NULL, "runtime_info content: %s", info);
    free(info);

    EXPECT(dnpu_model_load("/nonexistent/model.aimodel", DNPU_COMPUTE_CPU_ONLY) == NULL, "load of missing path");
    EXPECT(strlen(dnpu_error()) > 0, "error text after failed load");
    EXPECT(dnpu_model_load(asset, 99) == NULL, "load with unknown policy");

    DNPUModel *model = dnpu_model_load(asset, DNPU_COMPUTE_CPU_ONLY);
    EXPECT(model != NULL, "load fixture");
    if (!model) return 1;
    EXPECT(strlen(dnpu_error()) == 0, "error cleared after success");

    EXPECT(dnpu_model_function_count(model) == 1, "function count");
    EXPECT(strcmp(dnpu_model_function_name(model, 0), "main") == 0, "function name");
    EXPECT(dnpu_model_function_name(model, 5) == NULL, "function index out of range");
    EXPECT(dnpu_model_value_count(model, "main", DNPU_VALUE_INPUT) == 1, "input count");
    EXPECT(dnpu_model_value_count(model, "main", DNPU_VALUE_OUTPUT) == 2, "output count");
    EXPECT(dnpu_model_value_count(model, "main", DNPU_VALUE_STATE) == 0, "state count");
    EXPECT(dnpu_model_value_count(model, "nope", DNPU_VALUE_INPUT) == -1, "unknown function");

    int32_t type = -1, rank = -1;
    int64_t shape[DNPU_MAX_RANK] = {0};
    EXPECT(dnpu_model_value_descriptor(model, "main", DNPU_VALUE_INPUT, "x", &type, &rank, shape, DNPU_MAX_RANK) == DNPU_OK
               && type == DNPU_SCALAR_FLOAT32 && rank == 3 && shape[0] == 1 && shape[1] == 16 && shape[2] == 64,
           "input descriptor type=%d rank=%d", type, rank);
    EXPECT(dnpu_model_value_descriptor(model, "main", DNPU_VALUE_OUTPUT, "top", &type, &rank, shape, DNPU_MAX_RANK) == DNPU_OK
               && type == DNPU_SCALAR_INT32 && rank == 3,
           "output descriptor type=%d rank=%d", type, rank);

    DNPUSession *session = dnpu_session_create(model, "main");
    EXPECT(session != NULL, "session create");
    EXPECT(dnpu_session_create(model, "nope") == NULL, "session for unknown function");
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

    EXPECT(dnpu_session_wait(session, 0) == -1, "wait with nothing pending");
    EXPECT(dnpu_session_submit(session) == DNPU_OK, "submit");
    EXPECT(dnpu_session_submit(session) == DNPU_ERR_BUSY, "double submit");
    EXPECT(dnpu_session_release(session) == DNPU_ERR_BUSY, "release while pending");
    EXPECT(dnpu_session_wait(session, -1) == 1, "wait");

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

    length = 0;
    EXPECT(dnpu_session_report(session, NULL, 0, &length) == DNPU_ERR_BUFFER_TOO_SMALL, "report sizing");
    char *report = calloc(1, length + 1);
    EXPECT(dnpu_session_report(session, report, length, &length) == DNPU_OK, "report");
    printf("session report: %s\n", report);
    free(report);

    EXPECT(dnpu_session_release(session) == DNPU_OK, "session release");
    EXPECT(dnpu_session_release(session) == DNPU_ERR_STATE, "double session release");
    EXPECT(dnpu_model_release(model) == DNPU_OK, "model release");
    EXPECT(dnpu_model_function_count(model) == -1, "use after release");

    for (int i = 0; i < 50; i++) {
        DNPUModel *m = dnpu_model_load(asset, DNPU_COMPUTE_CPU_ONLY);
        DNPUSession *s = m ? dnpu_session_create(m, "main") : NULL;
        int ok = s && dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 3, x_shape, x, x_size) == DNPU_OK
                 && dnpu_session_submit(s) == DNPU_OK && dnpu_session_wait(s, -1) == 1
                 && dnpu_session_release(s) == DNPU_OK && dnpu_model_release(m) == DNPU_OK;
        EXPECT(ok, "lifecycle iteration %d", i);
        if (!ok) break;
    }

    free(x);
    free(ref);
    if (failures == 0) printf("abi_check: all expectations passed\n");
    return failures == 0 ? 0 : 1;
}
