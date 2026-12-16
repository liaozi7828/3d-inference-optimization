/* Time launch APIs reached through public dynamic symbols on the calling thread. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <time.h>

typedef struct {
    unsigned int x, y, z;
} dim3;

static _Thread_local bool measuring;
static _Thread_local uint64_t calls;
static _Thread_local uint64_t elapsed_ns;

void mesh_launch_probe_start(void) {
    calls = 0;
    elapsed_ns = 0;
    measuring = true;
}

void mesh_launch_probe_stop(uint64_t *stats) {
    measuring = false;
    stats[0] = calls;
    stats[1] = elapsed_ns;
}

static uint64_t monotonic_ns(void) {
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (uint64_t)value.tv_sec * 1000000000 + value.tv_nsec;
}

static void *resolve_launch(const char *name) {
    void *symbol = dlsym(RTLD_NEXT, name);
    if (!symbol) {
        /* torch may load CUDA libraries outside the global symbol scope. */
        const char *library = name[2] == 'd' ? "libcudart.so.12" : "libcuda.so.1";
        void *handle = dlopen(library, RTLD_LAZY | RTLD_NOLOAD);
        if (handle) {
            symbol = dlsym(handle, name);
            dlclose(handle);
        }
    }
    return symbol;
}

/* TLS avoids locking during measurement. During the real call the scope is
 * disabled so runtime calls that delegate to wrapped driver APIs count once. */
#define WRAP_LAUNCH(name, signature, arguments)                    \
    int name signature {                                         \
        static _Thread_local int (*next) signature;               \
        if (!next) {                                              \
            next = resolve_launch(#name);                        \
        }                                                         \
        if (!next) {                                              \
            return 302;                                           \
        }                                                         \
        if (!measuring) {                                         \
            return next arguments;                                \
        }                                                         \
        measuring = false;                                        \
        uint64_t started = monotonic_ns();                         \
        int result = next arguments;                              \
        elapsed_ns += monotonic_ns() - started;                    \
        ++calls;                                                  \
        measuring = true;                                         \
        return result;                                            \
    }

#define RUNTIME_LAUNCH(name)                                       \
    WRAP_LAUNCH(name, (const void *fn, dim3 grid, dim3 block,        \
                      void **args, size_t shared, void *stream),   \
                (fn, grid, block, args, shared, stream))

#define RUNTIME_EXTENDED_LAUNCH(name)                              \
    WRAP_LAUNCH(name, (const void *config, const void *fn, void **args), \
                (config, fn, args))

#define DRIVER_LAUNCH(name)                                        \
    WRAP_LAUNCH(name, (void *fn, unsigned gx, unsigned gy, unsigned gz, \
                      unsigned bx, unsigned by, unsigned bz,      \
                      unsigned shared, void *stream, void **args, void **extra), \
                (fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra))

#define DRIVER_EXTENDED_LAUNCH(name)                               \
    WRAP_LAUNCH(name, (const void *config, void *fn, void **args, void **extra), \
                (config, fn, args, extra))

RUNTIME_LAUNCH(cudaLaunchKernel)
RUNTIME_LAUNCH(cudaLaunchKernel_ptsz)
RUNTIME_EXTENDED_LAUNCH(cudaLaunchKernelExC)
RUNTIME_EXTENDED_LAUNCH(cudaLaunchKernelExC_ptsz)
DRIVER_LAUNCH(cuLaunchKernel)
DRIVER_LAUNCH(cuLaunchKernel_ptsz)
DRIVER_EXTENDED_LAUNCH(cuLaunchKernelEx)
DRIVER_EXTENDED_LAUNCH(cuLaunchKernelEx_ptsz)
