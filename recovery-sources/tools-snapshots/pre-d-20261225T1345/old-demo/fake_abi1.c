/*
 * A fake ABI 1 bridge for demonstrating finding F4 on the reviewed 5ff7e02
 * Java runtime, with no Core AI and no model. One function "main" with
 * float32 input "x" [1,2,3] and output "y". dnpu_session_set_input holds
 * the call in flight for 200 ms; dnpu_session_release marks the session
 * dead (memory is never freed, so the demonstration stays memory safe) and
 * set_input then records whether it was still running on a released handle.
 */
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LIVE 0x5E55104Eu
#define DEAD 0xDEADDEADu

typedef struct { uint32_t magic; } object_t;
static object_t the_model = {LIVE};
static _Atomic int uses_after_release = 0;
static _Atomic int set_input_in_flight = 0;

uint32_t dnpu_abi(void) { return 1; }
const char *dnpu_error(void) { return ""; }

static int json(const char *text, char *buffer, uint64_t capacity, uint64_t *length) {
    uint64_t n = strlen(text);
    *length = n;
    if (!buffer || capacity < n) return 6;
    memcpy(buffer, text, n);
    return 0;
}

int dnpu_runtime_info(char *b, uint64_t c, uint64_t *l) {
    return json("{\"available_compute_unit_kinds\":[\"cpu\"]}", b, c, l);
}
void *dnpu_model_load(const char *path, int policy) { (void)path; (void)policy; return &the_model; }
int dnpu_model_report(void *m, char *b, uint64_t c, uint64_t *l) {
    (void)m;
    return json("{\"requested_policy\":\"cpu-only\",\"runtime\":{\"available_compute_unit_kinds\":[\"cpu\"]}}", b, c, l);
}
int dnpu_model_function_count(void *m) { (void)m; return 1; }
const char *dnpu_model_function_name(void *m, int i) { (void)m; return i == 0 ? "main" : NULL; }
int dnpu_model_value_count(void *m, const char *f, int kind) { (void)m; (void)f; return kind == 2 ? 0 : 1; }
const char *dnpu_model_value_name(void *m, const char *f, int kind, int i) {
    (void)m; (void)f; (void)i;
    return kind == 0 ? "x" : "y";
}
int dnpu_model_value_descriptor(void *m, const char *f, int kind, const char *name, int32_t *type, int32_t *rank,
                                int64_t *shape, int32_t max_rank) {
    (void)m; (void)f; (void)kind; (void)name; (void)max_rank;
    *type = 1; *rank = 3; shape[0] = 1; shape[1] = 2; shape[2] = 3;
    return 0;
}
int dnpu_model_release(void *m) { (void)m; return 0; }

void *dnpu_session_create(void *m, const char *f) {
    (void)m; (void)f;
    object_t *s = malloc(sizeof *s);   /* never freed: release only marks it dead */
    s->magic = LIVE;
    return s;
}
int dnpu_session_set_input(object_t *s, const char *name, int type, int rank, const int64_t *shape,
                           const void *data, uint64_t bytes) {
    (void)name; (void)type; (void)rank; (void)shape; (void)data; (void)bytes;
    if (s->magic != LIVE) return 8;
    atomic_store(&set_input_in_flight, 1);
    usleep(200 * 1000);                 /* the call is in flight */
    if (s->magic != LIVE) {
        atomic_fetch_add(&uses_after_release, 1);
        fprintf(stderr, "FAKE ABI 1: dnpu_session_set_input was still running on a released session\n");
    }
    atomic_store(&set_input_in_flight, 0);
    return 0;
}
int dnpu_session_submit(object_t *s) { (void)s; return 0; }
int dnpu_session_wait(object_t *s, int64_t t) { (void)s; (void)t; return 1; }
int dnpu_session_output_descriptor(object_t *s, const char *n, int32_t *type, int32_t *rank, int64_t *shape,
                                   int32_t max_rank, uint64_t *bytes) {
    (void)s; (void)n; (void)max_rank;
    *type = 1; *rank = 3; shape[0] = 1; shape[1] = 2; shape[2] = 3; *bytes = 24;
    return 0;
}
int dnpu_session_read_output(object_t *s, const char *n, void *d, uint64_t c) { (void)s; (void)n; memset(d, 0, c); return 0; }
int dnpu_session_report(object_t *s, char *b, uint64_t c, uint64_t *l) { (void)s; return json("{}", b, c, l); }
int dnpu_session_release(object_t *s) {
    if (s->magic != LIVE) return 8;
    s->magic = DEAD;
    return 0;
}

int fake_uses_after_release(void) { return atomic_load(&uses_after_release); }
int fake_set_input_in_flight(void) { return atomic_load(&set_input_in_flight); }
