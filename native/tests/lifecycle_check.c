/*
 * Offline lifecycle, concurrency and validation check for ABI 2.
 *
 *   lifecycle_check [iterations]
 *
 * Links the test-hook build of the bridge (libdynamis_npu_testhooks), which
 * adds synthetic models that load, specialize and run no Core AI model. Every
 * call below goes through the real exported entry points: the handle table,
 * leases, release rules, policy table and input validation are the production
 * code. Hook points park a thread inside a call so that races are
 * deterministic. Prints one TAP line per expectation; exits nonzero on any
 * failure.
 *
 * Findings covered: F1 (exact release accounting, stale and reused handles),
 * F4 (close against running calls), F2 (overflowing dynamic shapes), F7
 * (interleaved layouts refused before any write), F3/F11 (negotiation and
 * status codes), policy refusal before any Core AI call; N1 review R3 (a
 * slot's last generation retires it; typed exhaustion) and R4 (each read
 * copies one result and is charged to it; the documented C sequence rule);
 * N1 session corrections B at the C ABI (input bindings persist across runs
 * by design, and a refused write leaves the earlier binding installed: the
 * native behaviour the Java run must not expose).
 */
#include "dynamis_npu.h"
#include "dynamis_npu_test_hooks.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures = 0;
static int checks = 0;

#define EXPECT(cond, ...)                                                       \
    do {                                                                        \
        checks++;                                                               \
        if (cond) {                                                             \
            printf("ok %d - ", checks);                                         \
            printf(__VA_ARGS__);                                                \
            printf("\n");                                                       \
        } else {                                                                \
            failures++;                                                         \
            printf("not ok %d - ", checks);                                     \
            printf(__VA_ARGS__);                                                \
            printf(" [%s:%d status %d: %s]\n", __FILE__, __LINE__,              \
                   dnpu_last_status(), dnpu_error());                           \
        }                                                                       \
        fflush(stdout);                                                         \
    } while (0)

/* Expectations inside worker threads are collected, not printed. */
static int worker_failures = 0;
static pthread_mutex_t worker_lock = PTHREAD_MUTEX_INITIALIZER;
static void worker_fail(const char *what, int status) {
    pthread_mutex_lock(&worker_lock);
    if (worker_failures++ < 10) fprintf(stderr, "worker failure: %s (status %d: %s)\n", what, status, dnpu_error());
    pthread_mutex_unlock(&worker_lock);
}

static const int64_t X_SHAPE[3] = {1, 2, 3};
static float X_DATA[6] = {1.5f, -2.0f, 3.25f, 0.0f, 7.0f, -0.5f};

static DNPUModel *synthetic(int32_t rank, const int64_t *shape, int32_t flags) {
    DNPUModel *m = NULL;
    int s = dnpu_test_model_open(rank, shape, flags, &m);
    return s == DNPU_OK ? m : NULL;
}

static int set_x(DNPUSession *s) {
    return dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 3, X_SHAPE, X_DATA, sizeof X_DATA);
}

/* Runs x -> y once and checks y == x. */
static int run_once(DNPUSession *s) {
    int32_t done = -1;
    float y[6] = {0};
    if (set_x(s) != DNPU_OK) return 0;
    if (dnpu_session_submit(s) != DNPU_OK) return 0;
    if (dnpu_session_await(s, -1, &done) != DNPU_OK || done != 1) return 0;
    if (dnpu_session_read_output(s, "y", y, sizeof y) != DNPU_OK) return 0;
    return memcmp(y, X_DATA, sizeof y) == 0;
}

static int32_t sessions_of(DNPUModel *m) {
    int32_t n = -1;
    return dnpu_test_session_count(m, &n) == DNPU_OK ? n : -1;
}

/* ---- negotiation, status codes, identity ---------------------------------- */

static void check_negotiation(void) {
    uint32_t abi = 0;
    uint64_t features = 0;
    uint64_t need = DNPU_FEATURE_STATUS_ON_EVERY_CALL | DNPU_FEATURE_GENERATION_HANDLES | DNPU_FEATURE_CALL_LEASES
                    | DNPU_FEATURE_POLICY_REFUSAL | DNPU_FEATURE_CHECKED_LAYOUT | DNPU_FEATURE_LIBRARY_IDENTITY;
    EXPECT(dnpu_abi() == DNPU_ABI_VERSION, "dnpu_abi() == %u", DNPU_ABI_VERSION);
    EXPECT(dnpu_negotiate(DNPU_ABI_VERSION, need, &abi, &features) == DNPU_OK && abi == 2 && (features & need) == need,
           "negotiate ABI 2 with every N1 feature");
    EXPECT((features & DNPU_FEATURE_TEST_HOOKS) != 0, "test-hook build reports the test-hooks bit");
    EXPECT(dnpu_negotiate(1, 0, &abi, &features) == DNPU_ERR_ABI_MISMATCH && abi == 2,
           "ABI 1 request refused with ABI_MISMATCH, library ABI still reported");
    EXPECT(dnpu_last_status() == DNPU_ERR_ABI_MISMATCH && strlen(dnpu_error()) > 0,
           "last status and message follow the failed call");
    EXPECT(dnpu_negotiate(3, 0, NULL, NULL) == DNPU_ERR_ABI_MISMATCH, "ABI 3 request refused");
    EXPECT(dnpu_negotiate(2, 1ull << 40, NULL, NULL) == DNPU_ERR_ABI_MISMATCH, "unknown required feature refused");
    char raw[16];
    uint32_t *misaligned = (uint32_t *)(raw + 1);
    EXPECT(dnpu_negotiate(2, 0, misaligned, NULL) == DNPU_ERR_INVALID_ARGUMENT, "misaligned out-pointer refused");
    EXPECT(dnpu_negotiate(2, 0, NULL, NULL) == DNPU_OK && dnpu_last_status() == DNPU_OK && strlen(dnpu_error()) == 0,
           "success clears status and message");

    uint64_t length = 0;
    EXPECT(dnpu_runtime_info(NULL, 0, &length) == DNPU_ERR_BUFFER_TOO_SMALL && length > 0, "runtime_info sizing");
    char *info = calloc(1, length + 1);
    EXPECT(dnpu_runtime_info(info, length, &length) == DNPU_OK, "runtime_info");
    Dl_info self;
    int found = dladdr((void *)dnpu_abi, &self);
    char expected[PATH_MAX + 32];
    snprintf(expected, sizeof expected, "\"library_path\":\"%s\"", found ? self.dli_fname : "?");
    /* JSONSerialization escapes '/' as '\/'; compare on the unescaped form. */
    char *unescaped = calloc(1, length + 1);
    for (size_t i = 0, j = 0; i < length; i++) {
        if (info[i] == '\\' && i + 1 < length && info[i + 1] == '/') continue;
        unescaped[j++] = info[i];
    }
    EXPECT(found && strstr(unescaped, expected) != NULL, "runtime_info names the loaded image %s", found ? self.dli_fname : "?");
    EXPECT(strstr(info, "\"abi\":2") != NULL && strstr(info, "exclude-gpu") != NULL && strstr(info, "call-leases") != NULL,
           "runtime_info reports ABI, features and the policy table");
    free(unescaped);
    free(info);
}

/* ---- policy refusal before Core AI ---------------------------------------- */

static void check_policies(void) {
    DNPUModel *m = (DNPUModel *)0x1;
    EXPECT(dnpu_model_open("/nonexistent/x.aimodel", DNPU_COMPUTE_EXCLUDE_GPU, &m) == DNPU_ERR_POLICY_REFUSED && m == NULL,
           "exclude-gpu refused before the asset is touched (POLICY_REFUSED, not LOAD_FAILED)");
    EXPECT(strstr(dnpu_error(), "cannot exclude the GPU") != NULL, "refusal explains the unenforceable restriction");
    m = (DNPUModel *)0x1;
    EXPECT(dnpu_model_open("/nonexistent/x.aimodel", DNPU_COMPUTE_REQUIRE_NEURAL_ENGINE, &m) == DNPU_ERR_POLICY_REFUSED
               && m == NULL,
           "require-neural-engine refused before the asset is touched");
    EXPECT(dnpu_model_open("/nonexistent/x.aimodel", 99, &m) == DNPU_ERR_INVALID_ARGUMENT, "unknown policy");
    EXPECT(dnpu_model_open("/nonexistent/x.aimodel", DNPU_COMPUTE_CPU_ONLY, &m) == DNPU_ERR_LOAD_FAILED && m == NULL,
           "missing asset is LOAD_FAILED (checked before any model load)");
    EXPECT(dnpu_model_open(NULL, DNPU_COMPUTE_CPU_ONLY, &m) == DNPU_ERR_INVALID_ARGUMENT, "null path");
    EXPECT(dnpu_model_open("/nonexistent/x.aimodel", DNPU_COMPUTE_CPU_ONLY, NULL) == DNPU_ERR_INVALID_ARGUMENT,
           "null out-pointer refused before work");
    char raw[32];
    DNPUModel **misaligned = (DNPUModel **)(raw + 3);
    EXPECT(dnpu_model_open("/nonexistent/x.aimodel", DNPU_COMPUTE_CPU_ONLY, misaligned) == DNPU_ERR_INVALID_ARGUMENT,
           "misaligned out-pointer refused before work");
}

/* ---- F1: exact accounting, the commission's two-session scenario ---------- */

static void check_f1_sequential(void) {
    DNPUModel *m = synthetic(3, X_SHAPE, 0);
    DNPUSession *a = NULL, *b = NULL;
    EXPECT(m != NULL && dnpu_session_open(m, "main", &a) == DNPU_OK && dnpu_session_open(m, "main", &b) == DNPU_OK,
           "F1: two sessions on one model");
    EXPECT(sessions_of(m) == 2, "F1: model counts 2 sessions");
    EXPECT(dnpu_session_release(a) == DNPU_OK, "F1: close session A");
    EXPECT(dnpu_session_release(a) == DNPU_ERR_STATE, "F1: repeated release of A is STATE");
    EXPECT(dnpu_session_release(a) == DNPU_ERR_STATE, "F1: third release of A is STATE");
    EXPECT(sessions_of(m) == 1, "F1: count fell exactly once (1 session remains)");
    EXPECT(dnpu_model_release(m) == DNPU_ERR_BUSY, "F1: model release refused while B is open");
    EXPECT(run_once(b), "F1: session B still runs after A's repeated release and the refused model release");
    EXPECT(dnpu_session_release(b) == DNPU_OK, "F1: final legitimate release of B");
    EXPECT(sessions_of(m) == 0, "F1: count is 0");
    EXPECT(dnpu_model_release(m) == DNPU_OK, "F1: model release succeeds once");
    EXPECT(dnpu_model_release(m) == DNPU_ERR_STATE, "F1: model release again is STATE");
    EXPECT(dnpu_session_release(b) == DNPU_ERR_STATE, "F1: released session after model release is STATE");
}

/* macOS has no start_barrier_t: a minimal reusable start barrier. */
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t cond;
    unsigned count, waiting, phase;
} start_barrier_t;

static void barrier_init(start_barrier_t *b, unsigned count) {
    pthread_mutex_init(&b->lock, NULL);
    pthread_cond_init(&b->cond, NULL);
    b->count = count;
    b->waiting = 0;
    b->phase = 0;
}

static void barrier_wait(start_barrier_t *b) {
    pthread_mutex_lock(&b->lock);
    unsigned phase = b->phase;
    if (++b->waiting == b->count) {
        b->waiting = 0;
        b->phase++;
        pthread_cond_broadcast(&b->cond);
    } else {
        while (phase == b->phase) pthread_cond_wait(&b->cond, &b->lock);
    }
    pthread_mutex_unlock(&b->lock);
}

static void barrier_destroy(start_barrier_t *b) {
    pthread_cond_destroy(&b->cond);
    pthread_mutex_destroy(&b->lock);
}

/* ---- F1: concurrent duplicate close ---------------------------------------- */

typedef struct {
    start_barrier_t *start;
    DNPUSession *session;
    DNPUModel *model;
    int status;
} racer_t;

static void *release_racer(void *arg) {
    racer_t *r = arg;
    barrier_wait(r->start);
    r->status = r->session ? dnpu_session_release(r->session) : dnpu_model_release(r->model);
    return NULL;
}

static void check_f1_concurrent(int iterations, int racers) {
    int bad_ok = 0, bad_other = 0, bad_count = 0, bad_model = 0;
    for (int it = 0; it < iterations; it++) {
        DNPUModel *m = synthetic(3, X_SHAPE, 0);
        DNPUSession *a = NULL, *b = NULL;
        if (!m || dnpu_session_open(m, "main", &a) != DNPU_OK || dnpu_session_open(m, "main", &b) != DNPU_OK) {
            bad_other++;
            break;
        }
        start_barrier_t start;
        barrier_init(&start, (unsigned)racers);
        pthread_t threads[16];
        racer_t r[16];
        for (int i = 0; i < racers; i++) {
            r[i] = (racer_t){&start, a, NULL, -1};
            pthread_create(&threads[i], NULL, release_racer, &r[i]);
        }
        int oks = 0;
        for (int i = 0; i < racers; i++) {
            pthread_join(threads[i], NULL);
            if (r[i].status == DNPU_OK) oks++;
            else if (r[i].status != DNPU_ERR_STATE) bad_other++;
        }
        barrier_destroy(&start);
        if (oks != 1) bad_ok++;
        if (sessions_of(m) != 1) bad_count++;
        if (dnpu_model_release(m) != DNPU_ERR_BUSY) bad_model++;
        if (dnpu_session_release(b) != DNPU_OK || dnpu_model_release(m) != DNPU_OK) bad_other++;
    }
    EXPECT(bad_ok == 0, "F1: %d x %d concurrent releases of one session: exactly one OK each time (%d violations)",
           iterations, racers, bad_ok);
    EXPECT(bad_other == 0, "F1: losers all return STATE; cleanup succeeds (%d violations)", bad_other);
    EXPECT(bad_count == 0, "F1: the model's session count fell exactly once each time (%d violations)", bad_count);
    EXPECT(bad_model == 0, "F1: model release stayed BUSY while the other session was open (%d violations)", bad_model);
}

static void check_model_release_race(int iterations) {
    int bad = 0;
    for (int it = 0; it < iterations; it++) {
        DNPUModel *m = synthetic(3, X_SHAPE, 0);
        start_barrier_t start;
        barrier_init(&start, 4);
        pthread_t threads[4];
        racer_t r[4];
        for (int i = 0; i < 4; i++) {
            r[i] = (racer_t){&start, NULL, m, -1};
            pthread_create(&threads[i], NULL, release_racer, &r[i]);
        }
        int oks = 0;
        for (int i = 0; i < 4; i++) {
            pthread_join(threads[i], NULL);
            oks += r[i].status == DNPU_OK;
            if (r[i].status != DNPU_OK && r[i].status != DNPU_ERR_STATE) bad++;
        }
        barrier_destroy(&start);
        if (oks != 1) bad++;
    }
    EXPECT(bad == 0, "F1: %d x 4 concurrent model releases: exactly one OK (%d violations)", iterations, bad);
}

/* ---- F1: stale handles and slot reuse ------------------------------------- */

static void check_stale_handles(void) {
    DNPUModel *m1 = synthetic(3, X_SHAPE, 0);
    EXPECT(dnpu_model_release(m1) == DNPU_OK, "stale: release model 1");
    DNPUModel *m2 = synthetic(3, X_SHAPE, 0);
    EXPECT(m2 != NULL && m2 != m1, "stale: model 2 reuses the slot under a new generation (%p vs %p)", (void *)m1,
           (void *)m2);
    int32_t n = 0;
    EXPECT(dnpu_model_count_functions(m1, &n) == DNPU_ERR_STATE, "stale: model 1 handle is STATE, not model 2");
    EXPECT(dnpu_model_release(m1) == DNPU_ERR_STATE, "stale: releasing model 1 again cannot release model 2");
    EXPECT(dnpu_model_count_functions(m2, &n) == DNPU_OK && n == 1, "stale: model 2 unaffected");

    DNPUSession *a = NULL, *c = NULL;
    dnpu_session_open(m2, "main", &a);
    EXPECT(dnpu_session_release(a) == DNPU_OK, "stale: release session A");
    EXPECT(dnpu_session_open(m2, "main", &c) == DNPU_OK && c != a, "stale: session C reuses A's slot, new generation");
    EXPECT(dnpu_session_release(a) == DNPU_ERR_STATE, "stale: A's handle cannot release C");
    EXPECT(set_x(a) == DNPU_ERR_STATE, "stale: A's handle cannot reach C's inputs");
    EXPECT(sessions_of(m2) == 1 && run_once(c), "stale: C still open and working, count 1");
    EXPECT(dnpu_session_release((DNPUSession *)m2) == DNPU_ERR_INVALID_ARGUMENT, "wrong kind: model handle as session");
    EXPECT(dnpu_model_release((DNPUModel *)c) == DNPU_ERR_INVALID_ARGUMENT, "wrong kind: session handle as model");
    EXPECT(dnpu_session_release((DNPUSession *)(uintptr_t)0x1234) == DNPU_ERR_STATE, "forged handle is STATE");
    EXPECT(dnpu_session_release(NULL) == DNPU_ERR_INVALID_ARGUMENT, "null handle is INVALID_ARGUMENT");
    EXPECT(dnpu_session_release(c) == DNPU_OK && dnpu_model_release(m2) == DNPU_OK, "stale: cleanup");
}

/* ---- creation and run failures --------------------------------------------- */

static void check_failures(void) {
    DNPUModel *m = synthetic(3, X_SHAPE, 2 /* fail session open */);
    DNPUSession *s = (DNPUSession *)0x1;
    EXPECT(dnpu_session_open(m, "main", &s) == DNPU_ERR_LOAD_FAILED && s == NULL, "creation failure is typed, out NULL");
    EXPECT(sessions_of(m) == 0, "creation failure leaves the count at 0");
    EXPECT(dnpu_session_open(m, "nope", &s) == DNPU_ERR_NOT_FOUND, "unknown function");
    EXPECT(dnpu_model_release(m) == DNPU_OK, "model releases after failed creations");

    m = synthetic(3, X_SHAPE, 4 /* fail run */);
    dnpu_session_open(m, "main", &s);
    int32_t done = -1;
    EXPECT(set_x(s) == DNPU_OK && dnpu_session_submit(s) == DNPU_OK, "failing run submitted");
    EXPECT(dnpu_session_await(s, -1, &done) == DNPU_ERR_EXECUTION_FAILED && done == 1, "failed run: EXECUTION_FAILED, completed");
    EXPECT(dnpu_session_await(s, 0, &done) == DNPU_ERR_STATE, "nothing pending after a failed run");
    EXPECT(dnpu_session_release(s) == DNPU_OK && dnpu_model_release(m) == DNPU_OK, "release after failure");
}

/* ---- F4: release against running calls (deterministic barriers) ---------- */

typedef struct {
    DNPUModel *model;
    DNPUSession *session;
    DNPUSession *opened;
    int status;
    int32_t completed;
} call_t;

static void *open_call(void *arg) {
    call_t *c = arg;
    c->status = dnpu_session_open(c->model, "main", &c->opened);
    return NULL;
}

static void *set_input_call(void *arg) {
    call_t *c = arg;
    c->status = set_x(c->session);
    return NULL;
}

static void *await_call(void *arg) {
    call_t *c = arg;
    c->status = dnpu_session_await(c->session, -1, &c->completed);
    return NULL;
}

static void check_f4(void) {
    /* Session creation versus model close. */
    DNPUModel *m = synthetic(3, X_SHAPE, 0);
    call_t c = {m, NULL, NULL, -1, 0};
    pthread_t t;
    dnpu_test_arm(DNPU_TEST_HOOK_SESSION_OPEN_BEFORE_REGISTER);
    pthread_create(&t, NULL, open_call, &c);
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_SESSION_OPEN_BEFORE_REGISTER, 5000) == DNPU_OK,
           "F4: session open parked inside the call, holding a model lease");
    EXPECT(dnpu_model_release(m) == DNPU_ERR_BUSY, "F4: model release during session creation is BUSY");
    dnpu_test_release(DNPU_TEST_HOOK_SESSION_OPEN_BEFORE_REGISTER);
    pthread_join(t, NULL);
    EXPECT(c.status == DNPU_OK && c.opened != NULL && sessions_of(m) == 1, "F4: creation completed and was counted");
    EXPECT(dnpu_model_release(m) == DNPU_ERR_BUSY, "F4: model release BUSY while the new session is open");

    /* Release versus an in-flight set_input. */
    DNPUSession *s = c.opened;
    call_t w = {m, s, NULL, -1, 0};
    dnpu_test_arm(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE);
    pthread_create(&t, NULL, set_input_call, &w);
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE, 5000) == DNPU_OK, "F4: set_input parked mid-call");
    EXPECT(dnpu_session_release(s) == DNPU_ERR_BUSY, "F4: session release during set_input is BUSY");
    int64_t live = 0, leases = 0;
    dnpu_test_census(&live, &leases);
    EXPECT(leases == 1, "F4: exactly one lease is held by the parked call (%lld)", (long long)leases);
    dnpu_test_release(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE);
    pthread_join(t, NULL);
    EXPECT(w.status == DNPU_OK, "F4: set_input completed after the refused release");

    /* Release versus a running inference and a blocked await. */
    dnpu_test_arm(DNPU_TEST_HOOK_RUN_BEGIN);
    EXPECT(dnpu_session_submit(s) == DNPU_OK, "F4: run submitted");
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_RUN_BEGIN, 5000) == DNPU_OK, "F4: run parked before completion");
    EXPECT(dnpu_session_release(s) == DNPU_ERR_BUSY, "F4: release while the run is pending is BUSY");
    int32_t done = -1;
    EXPECT(dnpu_session_await(s, 50, &done) == DNPU_OK && done == 0, "F4: bounded await times out, run still pending");
    call_t a = {m, s, NULL, -1, -1};
    pthread_create(&t, NULL, await_call, &a);
    /* The waiter holds the session's only lease once it is inside the call;
     * the state change to waiting follows under the session lock. */
    for (int spin = 0; spin < 5000; spin++) {
        int64_t lv = 0, ls = 0;
        dnpu_test_census(&lv, &ls);
        if (ls == 1) break;
        usleep(1000);
    }
    usleep(20 * 1000);
    EXPECT(dnpu_session_release(s) == DNPU_ERR_BUSY, "F4: release while another thread awaits is BUSY");
    EXPECT(dnpu_session_await(s, 0, &done) == DNPU_ERR_BUSY, "F4: a second waiter is BUSY");
    dnpu_test_release(DNPU_TEST_HOOK_RUN_BEGIN);
    pthread_join(t, NULL);
    EXPECT(a.status == DNPU_OK && a.completed == 1, "F4: the blocked await observed completion");
    float y[6] = {0};
    EXPECT(dnpu_session_read_output(s, "y", y, sizeof y) == DNPU_OK && memcmp(y, X_DATA, sizeof y) == 0,
           "F4: inputs and outputs stayed alive through completion (y == x)");
    EXPECT(dnpu_session_release(s) == DNPU_OK && dnpu_model_release(m) == DNPU_OK, "F4: clean release after completion");
}

/* ---- F2 and F7: validation before any write ------------------------------- */

static void check_validation(void) {
    int64_t dyn[2] = {-1, -1};
    DNPUModel *m = synthetic(2, dyn, 0);
    DNPUSession *s = NULL;
    dnpu_session_open(m, "main", &s);
    int32_t type = 0, rank = 0;
    int64_t shape[DNPU_MAX_RANK] = {0};
    EXPECT(dnpu_model_value_descriptor(m, "main", DNPU_VALUE_INPUT, "x", &type, &rank, shape, DNPU_MAX_RANK) == DNPU_OK
               && rank == 2 && shape[0] == -1 && shape[1] == -1,
           "F2: synthetic input has two dynamic dimensions");
    float tiny[6] = {0};
    int64_t huge[2] = {(int64_t)1 << 40, (int64_t)1 << 40};
    dnpu_test_arm(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE);
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, huge, tiny, sizeof tiny) == DNPU_ERR_INVALID_ARGUMENT
               && strstr(dnpu_error(), "overflows") != NULL,
           "F2: 2^40 x 2^40 dynamic shape is a typed overflow error; the process survives");
    int64_t max2[2] = {INT64_MAX, 2};
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, max2, tiny, sizeof tiny) == DNPU_ERR_INVALID_ARGUMENT,
           "F2: INT64_MAX x 2 is a typed overflow error");
    int64_t bytes_overflow[2] = {(int64_t)1 << 31, (int64_t)1 << 31};
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, bytes_overflow, tiny, sizeof tiny) == DNPU_ERR_INVALID_ARGUMENT,
           "F2: element count fits but byte count overflows: typed error");
    int64_t negative[2] = {-3, 2};
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, negative, tiny, sizeof tiny) == DNPU_ERR_SHAPE_MISMATCH,
           "F2: negative dimension refused");
    int64_t ok_shape[2] = {2, 3};
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, ok_shape, tiny, sizeof tiny - 4) == DNPU_ERR_INVALID_ARGUMENT,
           "F2: byte count mismatch refused");
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 3, ok_shape, tiny, sizeof tiny) == DNPU_ERR_SHAPE_MISMATCH,
           "rank mismatch refused");
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_INT32, 2, ok_shape, tiny, sizeof tiny) == DNPU_ERR_TYPE_MISMATCH,
           "type mismatch refused");
    char raw[64];
    int64_t *misaligned = (int64_t *)(raw + 4);
    memcpy(misaligned, ok_shape, sizeof ok_shape);
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, misaligned, tiny, sizeof tiny) == DNPU_ERR_INVALID_ARGUMENT,
           "misaligned shape pointer refused");
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE, 50) == DNPU_ERR_BUSY,
           "F2: none of the refused calls reached the write point");
    dnpu_test_release(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE);
    float v[6] = {1, 2, 3, 4, 5, 6}, y[6] = {0};
    int32_t done = 0;
    EXPECT(dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, ok_shape, v, sizeof v) == DNPU_OK
               && dnpu_session_submit(s) == DNPU_OK && dnpu_session_await(s, -1, &done) == DNPU_OK
               && dnpu_session_read_output(s, "y", y, sizeof y) == DNPU_OK && memcmp(v, y, sizeof v) == 0,
           "F2: a valid dynamic shape [2,3] still round-trips exactly");
    EXPECT(dnpu_session_read_output(s, "y", y, 8) == DNPU_ERR_BUFFER_TOO_SMALL, "small output buffer refused");
    dnpu_session_release(s);
    dnpu_model_release(m);

    m = synthetic(3, X_SHAPE, 1 /* interleaved input */);
    dnpu_session_open(m, "main", &s);
    dnpu_test_arm(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE);
    EXPECT(set_x(s) == DNPU_ERR_UNSUPPORTED && strstr(dnpu_error(), "interleaved") != NULL,
           "F7: interleaved input layout refused");
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE, 50) == DNPU_ERR_BUSY,
           "F7: refusal happened before the allocation and write point");
    dnpu_test_release(DNPU_TEST_HOOK_SET_INPUT_BEFORE_WRITE);
    EXPECT(dnpu_session_submit(s) == DNPU_ERR_STATE, "F7: nothing was stored: submit reports the input unset");
    dnpu_session_release(s);
    dnpu_model_release(m);
}

/* ---- concurrent mixed use: no leak, no deadlock --------------------------- */

typedef struct {
    DNPUModel *model;
    int rounds;
} worker_t;

static void *mixed_worker(void *arg) {
    worker_t *w = arg;
    for (int i = 0; i < w->rounds; i++) {
        DNPUSession *s = NULL;
        int st = dnpu_session_open(w->model, "main", &s);
        if (st != DNPU_OK) { worker_fail("open", st); continue; }
        if (!run_once(s)) worker_fail("run", dnpu_last_status());
        st = dnpu_session_release(s);
        if (st != DNPU_OK) worker_fail("release", st);
        st = dnpu_session_release(s);
        if (st != DNPU_ERR_STATE) worker_fail("second release", st);
    }
    return NULL;
}

static void check_mixed(int threads, int rounds) {
    DNPUModel *m = synthetic(3, X_SHAPE, 0);
    pthread_t t[16];
    worker_t w = {m, rounds};
    for (int i = 0; i < threads; i++) pthread_create(&t[i], NULL, mixed_worker, &w);
    int busy = 0;
    for (int i = 0; i < 200; i++) busy += dnpu_model_release(m) == DNPU_ERR_BUSY;
    for (int i = 0; i < threads; i++) pthread_join(t[i], NULL);
    EXPECT(worker_failures == 0, "mixed: %d threads x %d open/run/release/double-release rounds, no failure", threads, rounds);
    EXPECT(sessions_of(m) == 0, "mixed: session count back to 0");
    EXPECT(dnpu_model_release(m) == DNPU_OK, "mixed: model releases once all sessions closed (%d refused attempts meanwhile)",
           busy);
}

/* ---- R4: result reads, replacement and copy accounting -------------------- */

/* The session report's value for key, searched after the first occurrence of
 * scope (or from the start); -1 when absent. Reports are sorted-key JSON. */
static long report_number(DNPUSession *s, const char *scope, const char *key) {
    static char buffer[8192];
    uint64_t length = 0;
    if (dnpu_session_report(s, buffer, sizeof buffer - 1, &length) != DNPU_OK) return -1;
    buffer[length] = '\0';
    const char *from = scope ? strstr(buffer, scope) : buffer;
    if (!from) return -1;
    char pattern[96];
    snprintf(pattern, sizeof pattern, "\"%s\":", key);
    const char *at = strstr(from, pattern);
    return at ? strtol(at + strlen(pattern), NULL, 10) : -1;
}

static int run_2d(DNPUSession *s, int64_t rows, int64_t cols, const float *values) {
    int64_t shape[2] = {rows, cols};
    int32_t done = 0;
    return dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, shape, values, (uint64_t)(rows * cols) * 4) == DNPU_OK
           && dnpu_session_submit(s) == DNPU_OK && dnpu_session_await(s, -1, &done) == DNPU_OK && done == 1;
}

typedef struct {
    DNPUSession *session;
    float y[8];
    int status;
} reader_t;

static void *read_y(void *arg) {
    reader_t *r = arg;
    r->status = dnpu_session_read_output(r->session, "y", r->y, sizeof r->y);
    return NULL;
}

static void check_r4_results(void) {
    int64_t dyn[2] = {-1, -1};
    DNPUModel *m = synthetic(2, dyn, 0);
    DNPUSession *s = NULL;
    EXPECT(m && dnpu_session_open(m, "main", &s) == DNPU_OK, "R4: dynamic synthetic session");
    float v1[8], v2[8], v3[8];
    for (int i = 0; i < 8; i++) {
        v1[i] = 1.0f + (float)i;
        v2[i] = 101.0f + (float)i;
        v3[i] = 201.0f + (float)i;
    }
    EXPECT(run_2d(s, 2, 4, v1), "R4: result 1 is [2,4]");

    /* A newer result is published between a read's copy and its accounting. */
    reader_t a = {s, {0}, -1};
    pthread_t t;
    dnpu_test_arm(DNPU_TEST_HOOK_READ_OUTPUT_BEFORE_ACCOUNT);
    pthread_create(&t, NULL, read_y, &a);
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_READ_OUTPUT_BEFORE_ACCOUNT, 5000) == DNPU_OK,
           "R4: read of result 1 parked after its copy, before accounting");
    EXPECT(run_2d(s, 4, 2, v2), "R4: result 2 ([4,2], same byte count, other values) replaces result 1 meanwhile");
    dnpu_test_release(DNPU_TEST_HOOK_READ_OUTPUT_BEFORE_ACCOUNT);
    pthread_join(t, NULL);
    EXPECT(a.status == DNPU_OK && memcmp(a.y, v1, sizeof v1) == 0, "R4: that read copied exactly result 1's bytes");
    EXPECT(report_number(s, "\"outputs\"", "copies") == 0,
           "R4: result 2's copy count is 0: the old copy was not charged to the newer result (%ld)",
           report_number(s, "\"outputs\"", "copies"));
    EXPECT(report_number(s, NULL, "copies_of_replaced_results") == 1,
           "R4: the old copy is accounted as a copy of a replaced result (%ld)",
           report_number(s, NULL, "copies_of_replaced_results"));
    float y[8] = {0};
    EXPECT(dnpu_session_read_output(s, "y", y, sizeof y) == DNPU_OK && memcmp(y, v2, sizeof v2) == 0
               && report_number(s, "\"outputs\"", "copies") == 1,
           "R4: a read of result 2 returns result 2 and is charged to it");

    /* A direct C caller that does not serialize its sequence: a run completes
     * between output_descriptor and read_output. Each call is coherent on its
     * own; the pair is not, as the header documents. */
    int32_t type = 0, rank = 0;
    int64_t shape[DNPU_MAX_RANK] = {0};
    uint64_t bytes = 0;
    EXPECT(dnpu_session_output_descriptor(s, "y", &type, &rank, shape, DNPU_MAX_RANK, &bytes) == DNPU_OK && rank == 2
               && shape[0] == 4 && shape[1] == 2 && bytes == 32,
           "R4: descriptor describes result 2 ([4,2], 32 bytes)");
    reader_t b = {s, {0}, -1};
    dnpu_test_arm(DNPU_TEST_HOOK_READ_OUTPUT_BEGIN);
    pthread_create(&t, NULL, read_y, &b);
    EXPECT(dnpu_test_await_parked(DNPU_TEST_HOOK_READ_OUTPUT_BEGIN, 5000) == DNPU_OK, "R4: read parked before its snapshot");
    EXPECT(run_2d(s, 8, 1, v3), "R4: result 3 ([8,1]) completes between the descriptor and the read");
    dnpu_test_release(DNPU_TEST_HOOK_READ_OUTPUT_BEGIN);
    pthread_join(t, NULL);
    EXPECT(b.status == DNPU_OK && memcmp(b.y, v3, sizeof v3) == 0,
           "R4: the read copied all of result 3, never a mixture (an unserialized C caller sees the newer result)");
    EXPECT(report_number(s, "\"outputs\"", "copies") == 1 && report_number(s, NULL, "copies_of_replaced_results") == 1,
           "R4: that copy is charged to result 3, the result it copied");
    EXPECT(report_number(s, NULL, "result_serial") == 3, "R4: three results published (%ld)",
           report_number(s, NULL, "result_serial"));
    EXPECT(dnpu_session_release(s) == DNPU_OK && dnpu_model_release(m) == DNPU_OK, "R4: cleanup");
}

/* ---- R3: a slot's last generation retires it ------------------------------ */

static uint32_t generation_of(const void *handle) { return (uint32_t)((uintptr_t)handle >> 32); }
static uint32_t slot_of(const void *handle) { return (uint32_t)((uintptr_t)handle & 0xFFFFFFFFu); }

/* ---- session corrections B: the C ABI keeps input bindings ------------------ */

static int counters_of(DNPUModel *m, int64_t *writes, int64_t *runs) {
    return dnpu_test_model_counters(m, writes, runs) == DNPU_OK;
}

static int run_xw(DNPUSession *s, const float *x, const float *w, float *y, int set_x_input, int set_w_input) {
    static const int64_t shape[2] = {2, 3};
    int32_t done = -1;
    if (set_x_input && dnpu_session_set_input(s, "x", DNPU_SCALAR_FLOAT32, 2, shape, x, 6 * sizeof(float)) != DNPU_OK) return 0;
    if (set_w_input && dnpu_session_set_input(s, "w", DNPU_SCALAR_FLOAT32, 2, shape, w, 6 * sizeof(float)) != DNPU_OK) return 0;
    if (dnpu_session_submit(s) != DNPU_OK) return 0;
    if (dnpu_session_await(s, -1, &done) != DNPU_OK || done != 1) return 0;
    return dnpu_session_read_output(s, "y", y, 6 * sizeof(float)) == DNPU_OK;
}

static void check_bindings(void) {
    static const int64_t shape[2] = {2, 3};
    const float x1[6] = {1, 2, 3, 4, 5, 6}, w1[6] = {100, 200, 300, 400, 500, 600};
    const float x2[6] = {7, 8, 9, 10, 11, 12}, w2[6] = {-1, -2, -3, -4, -5, -6};
    float y[6];
    int64_t writes = -1, runs = -1;
    DNPUModel *m = synthetic(2, shape, DNPU_TEST_FLAG_TWO_INPUTS);
    DNPUSession *s = NULL;
    EXPECT(m && dnpu_session_open(m, "main", &s) == DNPU_OK, "B: two-input synthetic session opens");
    EXPECT(run_xw(s, x1, w1, y, 1, 1) && y[0] == 101 && y[5] == 606, "B: y = x1 + w1");
    EXPECT(counters_of(m, &writes, &runs) && writes == 2 && runs == 1, "B: 2 writes, 1 run");
    EXPECT(run_xw(s, x2, NULL, y, 1, 0) && y[0] == 107 && y[5] == 612,
           "B: a C caller that sets only x runs it with the persisting w1 (documented ABI rule)");
    EXPECT(dnpu_test_fail_next_input_write(m, "w") == DNPU_OK, "B: arm a refused write of w");
    EXPECT(dnpu_session_set_input(s, "w", DNPU_SCALAR_FLOAT32, 2, shape, w2, sizeof w2) == DNPU_ERR_UNSUPPORTED,
           "B: the armed write of w is refused");
    EXPECT(counters_of(m, &writes, &runs) && writes == 3 && runs == 2, "B: the refused write wrote nothing (3 writes, 2 runs)");
    EXPECT(run_xw(s, x2, NULL, y, 0, 0) && y[0] == 107, "B: after a refused write the earlier w1 binding stays installed");
    EXPECT(run_xw(s, x2, w2, y, 1, 1) && y[0] == 6 && y[5] == 6, "B: rewriting every input recovers (y = x2 + w2)");
    EXPECT(dnpu_session_release(s) == DNPU_OK && dnpu_model_release(m) == DNPU_OK, "B: release");
}

static void handle_stats(int64_t out[4]) {
    if (dnpu_test_handle_stats(&out[0], &out[1], &out[2], &out[3]) != DNPU_OK) out[0] = out[1] = out[2] = out[3] = -1;
}

static void check_r3_retirement(void) {
    int64_t before[4], after[4];
    handle_stats(before);
    EXPECT(before[0] == 0 && before[1] == 0, "R3: baseline: no live handle or lease (%lld slots, %lld retired)",
           (long long)before[3], (long long)before[2]);
    EXPECT(dnpu_test_handle_seed(UINT32_MAX - 1, 0) == DNPU_OK, "R3: free and new slots seeded to generation 2^32-2");
    EXPECT(dnpu_test_handle_seed(0, 0) == DNPU_ERR_INVALID_ARGUMENT, "R3: generation floor 0 refused");

    DNPUModel *m = synthetic(3, X_SHAPE, 0);
    DNPUSession *s1 = NULL, *s2 = NULL, *s3 = NULL;
    EXPECT(m && dnpu_session_open(m, "main", &s1) == DNPU_OK && generation_of(s1) == UINT32_MAX - 1,
           "R3: session 1 issued at generation 2^32-2 (got %u)", generation_of(s1));
    EXPECT(dnpu_session_release(s1) == DNPU_OK, "R3: release session 1");
    EXPECT(dnpu_session_open(m, "main", &s2) == DNPU_OK && slot_of(s2) == slot_of(s1) && generation_of(s2) == UINT32_MAX,
           "R3: last valid reuse: session 2 takes the same slot at generation 2^32-1 (slot %u gen %u)", slot_of(s2),
           generation_of(s2));
    EXPECT(run_once(s2) && dnpu_session_release(s1) == DNPU_ERR_STATE, "R3: session 2 works; session 1's token is STATE");
    EXPECT(dnpu_session_release(s2) == DNPU_OK && sessions_of(m) == 0, "R3: release at the last generation; parent count 0");
    EXPECT(dnpu_session_release(s2) == DNPU_ERR_STATE && dnpu_session_release(s1) == DNPU_ERR_STATE,
           "R3: duplicate and stale releases of the retired slot's tokens are STATE");
    handle_stats(after);
    EXPECT(after[2] == before[2] + 1, "R3: the slot is retired (retired %lld -> %lld)", (long long)before[2],
           (long long)after[2]);
    EXPECT(dnpu_session_open(m, "main", &s3) == DNPU_OK && slot_of(s3) != slot_of(s2),
           "R3: the next session gets another slot, never the retired one (slot %u, retired slot %u, gen %u)", slot_of(s3),
           slot_of(s2), generation_of(s3));
    EXPECT(set_x(s2) == DNPU_ERR_STATE && set_x(s1) == DNPU_ERR_STATE && run_once(s3) && sessions_of(m) == 1,
           "R3: old tokens never reach the new session; parent counts 1");
    EXPECT(dnpu_session_release(s3) == DNPU_OK && dnpu_model_release(m) == DNPU_OK, "R3: cleanup");

    /* Concurrent releases of a handle at the last generation. */
    int bad = 0;
    for (int it = 0; it < 50; it++) {
        if (dnpu_test_handle_seed(UINT32_MAX, 0) != DNPU_OK) { bad++; break; }
        DNPUModel *mm = synthetic(3, X_SHAPE, 0);
        int64_t st0[4], st1[4];
        handle_stats(st0);
        if (!mm || generation_of(mm) != UINT32_MAX) { bad++; break; }
        start_barrier_t start;
        barrier_init(&start, 4);
        pthread_t threads[4];
        racer_t r[4];
        for (int i = 0; i < 4; i++) {
            r[i] = (racer_t){&start, NULL, mm, -1};
            pthread_create(&threads[i], NULL, release_racer, &r[i]);
        }
        int oks = 0;
        for (int i = 0; i < 4; i++) {
            pthread_join(threads[i], NULL);
            oks += r[i].status == DNPU_OK;
            if (r[i].status != DNPU_OK && r[i].status != DNPU_ERR_STATE) bad++;
        }
        barrier_destroy(&start);
        handle_stats(st1);
        if (oks != 1 || st1[2] != st0[2] + 1 || st1[0] != 0) bad++;
    }
    EXPECT(bad == 0, "R3: 50 x 4 concurrent releases at the last generation: one OK, one retirement each (%d violations)", bad);

    /* Exhaustion: cap the table at the slots that exist; every non-retired slot
     * can still be used, then allocation fails with a typed error. */
    int64_t cap[4];
    handle_stats(cap);
    EXPECT(dnpu_test_handle_seed(1, cap[3]) == DNPU_OK, "R3: capacity capped at the %lld existing slots", (long long)cap[3]);
    int64_t usable = cap[3] - cap[2];
    DNPUModel **held = calloc((size_t)(usable + 1), sizeof *held);
    int64_t opened = 0;
    while (opened <= usable) {
        DNPUModel *h = NULL;
        if (dnpu_test_model_open(3, X_SHAPE, 0, &h) != DNPU_OK) break;
        held[opened++] = h;
    }
    EXPECT(opened == usable && dnpu_last_status() == DNPU_ERR_UNAVAILABLE,
           "R3: exhaustion after the %lld usable slots is UNAVAILABLE (opened %lld): %s", (long long)usable,
           (long long)opened, dnpu_error());
    int released_all = 1;
    for (int64_t i = 0; i < opened; i++) released_all &= dnpu_model_release(held[i]) == DNPU_OK;
    free(held);
    EXPECT(released_all, "R3: every handle opened before exhaustion releases");
}

int main(int argc, char **argv) {
    int iterations = argc > 1 ? atoi(argv[1]) : 2000;
    if (iterations <= 0) iterations = 2000;
    printf("# lifecycle_check: ABI %u, %d race iterations\n", dnpu_abi(), iterations);
    check_negotiation();
    check_policies();
    check_f1_sequential();
    check_f1_concurrent(iterations, 2);
    check_f1_concurrent(iterations / 4, 8);
    check_model_release_race(iterations / 4);
    check_stale_handles();
    check_failures();
    check_f4();
    check_validation();
    check_r4_results();
    check_mixed(8, 200);
    check_bindings();
    check_r3_retirement();   /* last: it seeds generations and caps the table */
    int64_t live = -1, leases = -1;
    dnpu_test_census(&live, &leases);
    EXPECT(live == 0 && leases == 0, "no handle or lease leaked (live %lld, leases %lld)", (long long)live, (long long)leases);
    printf("1..%d\n# %d passed, %d failed\n", checks, checks - failures, failures);
    return failures == 0 ? 0 : 1;
}
