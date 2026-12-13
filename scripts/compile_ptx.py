"""Build the CUDA C++ kernel with NVIDIA's runtime compiler (no MSVC required)."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("capability", help="e.g. 120 for compute capability 12.0")
    parser.add_argument("runtime", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    if os.name == "nt":
        directory = str(args.library.resolve().parent)
        dll_directory = os.add_dll_directory(directory)
        # NVRTC's own loader uses the traditional Windows DLL search path.
        os.environ["PATH"] = directory + os.pathsep + os.environ["PATH"]
    nv = c.CDLL(str(args.library.resolve()))
    program = c.c_void_p()
    pchar = c.POINTER(c.c_char_p)
    functions = {
        "nvrtcVersion": [c.POINTER(c.c_int), c.POINTER(c.c_int)],
        "nvrtcCreateProgram": [c.POINTER(c.c_void_p), c.c_char_p, c.c_char_p, c.c_int, pchar, pchar],
        "nvrtcCompileProgram": [c.c_void_p, c.c_int, pchar],
        "nvrtcGetProgramLogSize": [c.c_void_p, c.POINTER(c.c_size_t)],
        "nvrtcGetProgramLog": [c.c_void_p, c.POINTER(c.c_char)],
        "nvrtcGetPTXSize": [c.c_void_p, c.POINTER(c.c_size_t)],
        "nvrtcGetPTX": [c.c_void_p, c.POINTER(c.c_char)],
        "nvrtcDestroyProgram": [c.POINTER(c.c_void_p)],
    }
    for name, types in functions.items():
        getattr(nv, name).argtypes = types
    nv.nvrtcGetErrorString.argtypes = [c.c_int]
    nv.nvrtcGetErrorString.restype = c.c_char_p

    def check(code):
        if code:
            raise RuntimeError(nv.nvrtcGetErrorString(code).decode())

    def get_buffer(size_getter, data_getter):
        n = c.c_size_t()
        check(size_getter(program, c.byref(n)))
        buffer = c.create_string_buffer(n.value)
        check(data_getter(program, buffer))
        return buffer.value

    major, minor = c.c_int(), c.c_int()
    check(nv.nvrtcVersion(c.byref(major), c.byref(minor)))
    flags = ["--std=c++17", "--fmad=false", f"--gpu-architecture=compute_{args.capability}"]
    print(f"NVIDIA NVRTC {major.value}.{minor.value} {' '.join(flags)}")
    check(nv.nvrtcCreateProgram(c.byref(program), args.source.read_bytes(),
                                args.source.name.encode(), 0, None, None))
    try:
        options = (c.c_char_p * len(flags))(*(flag.encode() for flag in flags))
        status = nv.nvrtcCompileProgram(program, len(flags), options)
        log = get_buffer(nv.nvrtcGetProgramLogSize, nv.nvrtcGetProgramLog)
        if log:
            print(log.decode(errors="replace"))
        check(status)
        args.output.write_bytes(get_buffer(nv.nvrtcGetPTXSize, nv.nvrtcGetPTX))
    finally:
        check(nv.nvrtcDestroyProgram(c.byref(program)))
    runtime = c.CDLL(str(args.runtime.resolve()))
    version = c.c_int()
    runtime.cudaRuntimeGetVersion.argtypes = [c.POINTER(c.c_int)]
    status = runtime.cudaRuntimeGetVersion(c.byref(version))
    if status:
        raise RuntimeError(f"cudaRuntimeGetVersion returned {status}")
    info = {"device_compiler": "NVIDIA NVRTC", "nvrtc_version": f"{major.value}.{minor.value}",
            "nvrtc_library": args.library.name, "cuda_runtime_version_integer": version.value,
            "cuda_runtime_library": args.runtime.name, "architecture": f"compute_{args.capability}",
            "device_flags": flags, "device_code": "PTX JIT-loaded by CUDA Runtime"}
    args.metadata.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
