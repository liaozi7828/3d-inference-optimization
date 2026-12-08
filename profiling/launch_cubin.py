"""Launch the exported CUDA kernels using the native Driver API (Windows or Linux)."""

import argparse
from array import array
import ctypes as c
import json
import os
import random
from pathlib import Path


def run(path, names, repeats):
    manifest = json.loads((path / "launch.json").read_text())
    cuda = c.WinDLL("nvcuda.dll") if os.name == "nt" else c.CDLL("libcuda.so.1")
    status = c.c_int
    handle = c.c_void_p
    pointer = c.c_uint64
    u = c.c_uint
    p = c.POINTER

    def api(name, *types):
        method = getattr(cuda, name)
        method.argtypes, method.restype = list(types), status

        def check(*values):
            result = method(*values)
            if result:
                raise RuntimeError(f"{name} returned CUDA status {result}")
        return check

    init = api("cuInit", u)
    get_device = api("cuDeviceGet", p(status), status)
    context_create = api("cuCtxCreate_v2", p(handle), u, status)
    context_release = api("cuCtxDestroy_v2", handle)
    allocate = api("cuMemAlloc_v2", p(pointer), c.c_size_t)
    free = api("cuMemFree_v2", pointer)
    clear = api("cuMemsetD8_v2", pointer, c.c_ubyte, c.c_size_t)
    upload = api("cuMemcpyHtoD_v2", pointer, handle, c.c_size_t)
    module_load = api("cuModuleLoadData", p(handle), handle)
    module_unload = api("cuModuleUnload", handle)
    module_symbol = api("cuModuleGetFunction", p(handle), handle, c.c_char_p)
    if hasattr(cuda, "cuFuncSetAttribute"):
        set_attribute = api("cuFuncSetAttribute", handle, status, status)
    launch = api("cuLaunchKernel", handle, u, u, u, u, u, u, u, handle, p(handle), p(handle))
    sync = api("cuCtxSynchronize")
    device, context = status(), handle()
    init(0)
    get_device(c.byref(device), 0)
    context_create(c.byref(context), 0, device)
    seed = random.Random(42)
    try:
        for name in names or manifest:
            plan = manifest[name]
            cubin = c.create_string_buffer((path / f"{name}.cubin").read_bytes())
            module, function = handle(), handle()
            module_load(c.byref(module), cubin)
            buffers = []
            try:
                module_symbol(c.byref(function), module, plan["symbol"].encode())
                if plan["shared_bytes"] > 48 * 1024:
                    set_attribute(function, 8, plan["shared_bytes"])
                for index, size in enumerate(plan["buffers"]):
                    value = pointer()
                    allocate(c.byref(value), size)
                    buffers.append(value)
                    clear(value, 0, size)
                    if index == len(plan["buffers"]) - 1:
                        continue
                    if name == "sparse" and index == 1:
                        source = array("q", (seed.randrange(-1, 1024) for _ in range(size // 8)))
                    else:
                        # Binary16 magnitudes 0.125–0.25 and both signs, with
                        # varying mantissa to exercise representative loads.
                        source = array("H", ((0x3000 | seed.randrange(1024) | (seed.randrange(2) << 15))
                                             for _ in range(size // 2)))
                    host = (c.c_ubyte * size).from_buffer(source)
                    upload(value, c.cast(host, handle), size)
                # CUDA parameters are pointers to the runtime pointer values.
                parameters = [*buffers, pointer(0), pointer(0)]
                params = (handle * len(parameters))(*(c.addressof(value) for value in parameters))
                for _ in range(repeats):
                    launch(function, *plan["grid"], plan["threads"], 1, 1, plan["shared_bytes"], None, params, None)
                sync()
                print(f"{name} launched {repeats} times", flush=True)
            finally:
                for value in buffers:
                    free(value)
                module_unload(module)
    finally:
        context_release(context)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--kernels", nargs="+")
    args = parser.parse_args()
    run(args.path, args.kernels, args.repeats)
