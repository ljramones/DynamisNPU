/*
 * Impostor libraries for the Java loader tests. None of them is a bridge;
 * each fails one loading step in a specific way:
 *
 *   -DSTUB_ABI1         reports ABI 1 and exports ABI 1 names (dnpu_model_load)
 *   -DSTUB_ABI3         reports ABI 3
 *   -DSTUB_NO_FEATURES  reports ABI 2 but negotiation finds required features missing
 *   -DSTUB_IMPOSTOR     negotiates ABI 2 and exports every symbol, but reports another
 *                       image as its own library path (identity check)
 *   -DSTUB_NOT_A_BRIDGE exports no dnpu_abi at all
 *
 * Built by native/build.sh; never packaged.
 */
#include <stdint.h>
#include <string.h>

#define DNPU_ERR_INVALID_ARGUMENT 1
#define DNPU_ERR_BUFFER_TOO_SMALL 6
#define DNPU_ERR_UNAVAILABLE 11
#define DNPU_ERR_ABI_MISMATCH 12

#if defined(STUB_NOT_A_BRIDGE)
int not_a_dynamis_bridge(void) { return 0; }
#else

#if defined(STUB_ABI1)
uint32_t dnpu_abi(void) { return 1; }
void *dnpu_model_load(const char *path, int policy) { (void)path; (void)policy; return 0; }
const char *dnpu_error(void) { return "ABI 1 stub"; }
#elif defined(STUB_ABI3)
uint32_t dnpu_abi(void) { return 3; }
#else
uint32_t dnpu_abi(void) { return 2; }
#endif

#if defined(STUB_NO_FEATURES) || defined(STUB_IMPOSTOR)
static const char *message = "";
const char *dnpu_error(void) { return message; }
int dnpu_last_status(void) { return 0; }

int dnpu_negotiate(uint32_t abi, uint64_t required, uint32_t *library_abi, uint64_t *library_features) {
#if defined(STUB_NO_FEATURES)
    const uint64_t provided = 0x1;   /* status-on-every-call only */
#else
    const uint64_t provided = 0x3f;
#endif
    if (library_abi) *library_abi = 2;
    if (library_features) *library_features = provided;
    if (abi != 2) { message = "stub: ABI mismatch"; return DNPU_ERR_ABI_MISMATCH; }
    if (required & ~provided) { message = "stub: library lacks required features"; return DNPU_ERR_ABI_MISMATCH; }
    message = "";
    return 0;
}
#endif

#if defined(STUB_IMPOSTOR)
int dnpu_runtime_info(char *buffer, uint64_t capacity, uint64_t *length) {
    static const char json[] =
        "{\"abi\":2,\"features\":[],\"library_path\":\"/usr/lib/libSystem.B.dylib\"}";
    uint64_t n = sizeof json - 1;
    if (!length) return DNPU_ERR_INVALID_ARGUMENT;
    *length = n;
    if (!buffer || capacity < n) return DNPU_ERR_BUFFER_TOO_SMALL;
    memcpy(buffer, json, n);
    return 0;
}
#define DUMMY(name) int name(void) { message = "stub: not implemented"; return DNPU_ERR_UNAVAILABLE; }
DUMMY(dnpu_model_open)
DUMMY(dnpu_model_report)
DUMMY(dnpu_model_count_functions)
DUMMY(dnpu_model_get_function_name)
DUMMY(dnpu_model_count_values)
DUMMY(dnpu_model_get_value_name)
DUMMY(dnpu_model_value_descriptor)
DUMMY(dnpu_model_release)
DUMMY(dnpu_session_open)
DUMMY(dnpu_session_set_input)
DUMMY(dnpu_session_submit)
DUMMY(dnpu_session_await)
DUMMY(dnpu_session_output_descriptor)
DUMMY(dnpu_session_read_output)
DUMMY(dnpu_session_report)
DUMMY(dnpu_session_release)
#endif

#endif
