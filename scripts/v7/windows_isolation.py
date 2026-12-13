"""Run a field check in an AppContainer without network capabilities or child processes."""

import ctypes as ct
import msvcrt
import os
import subprocess
import tempfile
import uuid
from contextlib import contextmanager, nullcontext
from ctypes import wintypes as wt
from pathlib import Path


class Startup(ct.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("reserved", wt.LPWSTR),
        ("desktop", wt.LPWSTR),
        ("title", wt.LPWSTR),
        ("x", wt.DWORD),
        ("y", wt.DWORD),
        ("cx", wt.DWORD),
        ("cy", wt.DWORD),
        ("chars_x", wt.DWORD),
        ("chars_y", wt.DWORD),
        ("fill", wt.DWORD),
        ("flags", wt.DWORD),
        ("show", wt.WORD),
        ("reserved_size", wt.WORD),
        ("reserved_ptr", ct.c_void_p),
        ("stdin", wt.HANDLE),
        ("stdout", wt.HANDLE),
        ("stderr", wt.HANDLE),
    ]


class StartupEx(ct.Structure):
    _fields_ = [("startup", Startup), ("attributes", ct.c_void_p)]


class ProcessInfo(ct.Structure):
    _fields_ = [("process", wt.HANDLE), ("thread", wt.HANDLE), ("pid", wt.DWORD), ("tid", wt.DWORD)]


class Capabilities(ct.Structure):
    _fields_ = [
        ("sid", ct.c_void_p),
        ("caps", ct.c_void_p),
        ("count", wt.DWORD),
        ("reserved", wt.DWORD),
    ]


@contextmanager
def readable_staging_tree(root, sid):
    """Grant this disposable profile read/execute on the caller's staged runtime."""
    identity = wt.LPWSTR()
    advapi = ct.WinDLL("advapi32", use_last_error=True)
    convert = advapi.ConvertSidToStringSidW
    convert.argtypes, convert.restype = [ct.c_void_p, ct.POINTER(wt.LPWSTR)], wt.BOOL
    if not convert(sid, ct.byref(identity)):
        raise ct.WinError(ct.get_last_error())
    try:
        trustee = "*" + identity.value
    finally:
        local_free = ct.WinDLL("kernel32").LocalFree
        local_free.argtypes, local_free.restype = [ct.c_void_p], ct.c_void_p
        local_free(ct.cast(identity, ct.c_void_p))
    command = ["icacls.exe", str(root)]
    subprocess.run(
        [*command, "/grant:r", trustee + ":(OI)(CI)(RX)"], check=True, stdout=subprocess.DEVNULL
    )
    try:
        yield
    finally:
        subprocess.run([*command, "/remove:g", trustee], check=True, stdout=subprocess.DEVNULL)


def run_isolated(
    program: Path,
    entry: str | list[str],
    raw: bytes,
    cwd: str,
    env: dict,
    *,
    stdout_sink=None,
    staged_runtime=False,
):
    command = [str(program), *([entry] if isinstance(entry, str) else entry)]
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    userenv = ct.WinDLL("userenv", use_last_error=True)
    vp = ct.c_void_p
    size = ct.c_size_t
    byref = ct.byref

    def api(name, result, *args):
        func = getattr(kernel, name)
        func.restype, func.argtypes = result, args
        return func

    init = api(
        "InitializeProcThreadAttributeList", wt.BOOL, vp, wt.DWORD, wt.DWORD, ct.POINTER(size)
    )
    update = api("UpdateProcThreadAttribute", wt.BOOL, vp, wt.DWORD, size, vp, size, vp, vp)
    delete = api("DeleteProcThreadAttributeList", None, vp)
    create = api(
        "CreateProcessW",
        wt.BOOL,
        wt.LPCWSTR,
        wt.LPWSTR,
        vp,
        vp,
        wt.BOOL,
        wt.DWORD,
        vp,
        wt.LPCWSTR,
        ct.POINTER(StartupEx),
        ct.POINTER(ProcessInfo),
    )
    wait = api("WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
    code = api("GetExitCodeProcess", wt.BOOL, wt.HANDLE, ct.POINTER(wt.DWORD))
    terminate = api("TerminateProcess", wt.BOOL, wt.HANDLE, wt.UINT)
    close = api("CloseHandle", wt.BOOL, wt.HANDLE)
    free = ct.WinDLL("advapi32").FreeSid
    free.argtypes, free.restype = [vp], vp

    def check(ok):
        if not ok:
            raise ct.WinError(ct.get_last_error())

    make_profile = userenv.CreateAppContainerProfile
    make_profile.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, vp, wt.DWORD, ct.POINTER(vp)]
    make_profile.restype = wt.LONG
    drop_profile = userenv.DeleteAppContainerProfile
    drop_profile.argtypes, drop_profile.restype = [wt.LPCWSTR], wt.LONG
    name = "AshFieldVerifier." + uuid.uuid4().hex
    sid = vp()
    hr = make_profile(name, name, "Temporary offline field verification", None, 0, byref(sid))
    if hr < 0:
        raise OSError(f"CreateAppContainerProfile failed {hr & 0xFFFFFFFF:#x}")
    caps = Capabilities(sid, None, 0, 0)
    block_child = wt.DWORD(1)
    length = size()
    # Prohibit dynamic code as well as descendant processes.
    no_dynamic_code = ct.c_uint64(1 << 36)
    init(None, 4, 0, byref(length))
    buf = ct.create_string_buffer(length.value)
    try:
        check(init(buf, 4, 0, byref(length)))
        try:
            check(update(buf, 0, 0x20009, byref(caps), ct.sizeof(caps), None, None))
            check(update(buf, 0, 0x2000E, byref(block_child), ct.sizeof(block_child), None, None))
            check(
                update(
                    buf, 0, 0x20007, byref(no_dynamic_code), ct.sizeof(no_dynamic_code), None, None
                )
            )
            with (
                readable_staging_tree(program.parent, sid) if staged_runtime else nullcontext(),
                tempfile.TemporaryFile() as source,
                (
                    tempfile.TemporaryFile() if stdout_sink is None else nullcontext(stdout_sink)
                ) as out,
                tempfile.TemporaryFile() as err,
            ):
                source.write(raw)
                source.seek(0)
                handles = (wt.HANDLE * 3)(
                    *(msvcrt.get_osfhandle(f.fileno()) for f in (source, out, err))
                )
                for h in handles:
                    os.set_handle_inheritable(h, True)
                check(update(buf, 0, 0x20002, handles, ct.sizeof(handles), None, None))
                si = StartupEx()
                si.attributes = ct.addressof(buf)
                si.startup.cb, si.startup.flags = ct.sizeof(si), 0x100
                si.startup.stdin, si.startup.stdout, si.startup.stderr = handles
                proc = ProcessInfo()
                cmd = ct.create_unicode_buffer(subprocess.list2cmdline(command))
                block = ct.create_unicode_buffer(
                    "\0".join(f"{k}={v}" for k, v in sorted(env.items())) + "\0\0"
                )
                # A detached console binary can initialize without a child console host.
                check(
                    create(
                        str(program),
                        cmd,
                        None,
                        None,
                        True,
                        0x00080408,
                        block,
                        cwd,
                        byref(si),
                        byref(proc),
                    )
                )
                try:
                    status = wait(proc.process, 300000 if stdout_sink is not None else 60000)
                    if status != 0:
                        terminate(proc.process, 1)
                        wait(proc.process, 5000)
                        raise RuntimeError(f"isolated process wait returned {status}")
                    exit_code = wt.DWORD()
                    check(code(proc.process, byref(exit_code)))
                finally:
                    close(proc.thread)
                    close(proc.process)
                    for h in handles:
                        os.set_handle_inheritable(h, False)
                out.seek(0)
                err.seek(0)
                stdout = out.read() if stdout_sink is None else b""
                return subprocess.CompletedProcess(command, exit_code.value, stdout, err.read())
        finally:
            delete(buf)
    finally:
        free(sid)
        hr = drop_profile(name)
        if hr < 0:
            raise OSError(f"DeleteAppContainerProfile({name}) failed {hr & 0xFFFFFFFF:#x}")
