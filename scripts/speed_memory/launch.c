/* SPDX-License-Identifier: BSD-3-Clause */
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sched.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/wait.h>

/* launch CORE CMD ARGS...: run CMD alone on CORE. Print wall seconds, CPU seconds, peak resident
   KiB and forced context switches. This program is small, so the peak is that of CMD. */
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    char *end;
    errno = 0;
    const long core = strtol(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || core < 0 || core >= CPU_SETSIZE) {
        fprintf(stderr, "launch: %s is not a core number\n", argv[1]);
        return 2;
    }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((size_t)core, &set);
        if (sched_setaffinity(0, sizeof set, &set) != 0) _exit(126);
        int out = open("/dev/null", O_WRONLY);
        if (out < 0 || dup2(out, 1) < 0) _exit(126);
        execv(argv[2], argv + 2);
        _exit(127);
    }
    int status;
    struct rusage r;
    if (wait4(pid, &status, 0, &r) < 0) return 2;
    clock_gettime(CLOCK_MONOTONIC, &b);
    printf("%.6f %.6f %ld %ld\n", (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9,
           r.ru_utime.tv_sec + r.ru_stime.tv_sec + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) * 1e-6,
           r.ru_maxrss, r.ru_nivcsw);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
