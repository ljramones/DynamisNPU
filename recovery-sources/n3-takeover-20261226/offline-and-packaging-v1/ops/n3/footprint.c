#include <libproc.h>
#include <sys/resource.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    struct rusage_info_v0 usage = {0};
    if (proc_pid_rusage(getppid(), RUSAGE_INFO_V0, (rusage_info_t *)&usage)) return 2;
    printf("%" PRIu64 "\n", usage.ri_phys_footprint);
    return 0;
}
