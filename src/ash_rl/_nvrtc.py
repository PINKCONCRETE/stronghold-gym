"""Compile header-free inference kernels in a short-lived Windows child."""

import ctypes as ct
import os
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path


def bundled_compiler(*, platform: str = sys.platform) -> ct.CDLL | None:
    """Only look for Windows DLLs on Windows, without initializing a CUDA context."""
    if platform != "win32":
        return None
    package = find_spec("torch")
    if package is None or not package.origin:
        return None
    root = Path(package.origin).resolve().parent / "lib"
    libraries = list(root.glob("nvrtc64_*_0.dll"))
    if len(libraries) != 1:
        return None
    try:
        api = ct.CDLL(str(libraries[0]))
        major, minor = ct.c_int(), ct.c_int()
        if api.nvrtcVersion(ct.byref(major), ct.byref(minor)):
            return None
        # NVRTC looks this companion up by name. Load its matching file by
        # absolute path before compilation, without changing the process PATH.
        ct.CDLL(str(root / f"nvrtc-builtins64_{major.value}{minor.value}.dll"))
        return api
    except OSError:
        return None


def compile_cuda(api: ct.CDLL, source: bytes, arch: str) -> bytes:
    ptr = ct.c_void_p
    api.nvrtcCreateProgram.argtypes = [
        ct.POINTER(ptr),
        ct.c_char_p,
        ct.c_char_p,
        ct.c_int,
        ptr,
        ptr,
    ]
    api.nvrtcCompileProgram.argtypes = [ptr, ct.c_int, ct.POINTER(ct.c_char_p)]
    api.nvrtcGetProgramLogSize.argtypes = [ptr, ct.POINTER(ct.c_size_t)]
    api.nvrtcGetProgramLog.argtypes = [ptr, ptr]
    api.nvrtcGetCUBINSize.argtypes = [ptr, ct.POINTER(ct.c_size_t)]
    api.nvrtcGetCUBIN.argtypes = [ptr, ptr]
    api.nvrtcDestroyProgram.argtypes = [ct.POINTER(ptr)]
    api.nvrtcGetErrorString.argtypes = [ct.c_int]
    api.nvrtcGetErrorString.restype = ct.c_char_p

    def check(code: int) -> None:
        if code:
            raise RuntimeError(api.nvrtcGetErrorString(code).decode(errors="replace"))

    program = ptr()
    check(api.nvrtcCreateProgram(ct.byref(program), source, b"add_norm.cu", 0, None, None))
    try:
        options = (ct.c_char_p * 1)(f"--gpu-architecture=sm_{arch}".encode("ascii"))
        size = ct.c_size_t()
        result = api.nvrtcCompileProgram(program, len(options), options)
        if result:
            check(api.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(api.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"NVRTC error {result}: {log.value.decode(errors='replace')}")
        check(api.nvrtcGetCUBINSize(program, ct.byref(size)))
        cubin = ct.create_string_buffer(size.value)
        check(api.nvrtcGetCUBIN(program, cubin))
        return cubin.raw
    finally:
        api.nvrtcDestroyProgram(ct.byref(program))


def kernel_source(bf16: bool) -> str:
    source = Path(__file__).with_name("fused_inference.cu").read_text(encoding="utf-8")
    return "#define ASH_BF16 1\n" + source if bf16 else source


def main() -> None:
    arch = sys.argv[1]
    if not arch.isdecimal():
        raise ValueError("Expected a numeric CUDA compute capability")
    if sys.argv[2:] not in ([], ["bf16"]):
        raise ValueError("Unexpected kernel datatype")
    source = kernel_source(sys.argv[2:] == ["bf16"])
    api = bundled_compiler()
    if api is not None:
        binary = compile_cuda(api, source.encode(), arch)
    else:
        # Keep PyTorch's library discovery for other CUDA installations.
        import torch

        os.environ.setdefault("CUDA_HOME", str(Path(torch.__file__).parent))
        compile_module = import_module("torch.cuda._utils")._nvrtc_compile
        binary, _ = compile_module(source, "add_norm", compute_capability=arch)
    sys.stdout.buffer.write(binary)


if __name__ == "__main__":
    main()
