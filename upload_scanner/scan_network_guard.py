"""Restrict Linux ClamAV child processes before they see untrusted bytes.

This is defense in depth, not a substitute for a separately isolated network.
The server and signature updater are not subject to this child-only filter.
"""
from __future__ import annotations

import ctypes as c
import errno
import os
import resource
import sys

_DENIED = (
    "socket", "socketpair", "socketcall", "connect", "bind", "listen", "accept",
    "accept4", "sendto", "sendmsg", "sendmmsg", "recvfrom", "recvmsg", "recvmmsg",
    "getsockopt", "setsockopt", "shutdown", "io_uring_setup", "io_uring_enter",
    "io_uring_register", "pidfd_getfd", "ptrace", "process_vm_readv",
    "process_vm_writev", "bpf", "perf_event_open", "setns", "unshare",
    "mount", "umount2", "pivot_root", "open_by_handle_at", "kexec_load",
    "kexec_file_load",
)

def restrict_network():
    if sys.platform != "linux":
        raise RuntimeError("Linux scanner sandbox required")
    libc = c.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [c.c_int, c.c_ulong, c.c_ulong, c.c_ulong, c.c_ulong]
    libc.prctl.restype = c.c_int
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(c.get_errno(), "scanner process restrictions unavailable")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sec = c.CDLL("libseccomp.so.2", use_errno=True)
    sec.seccomp_init.argtypes = [c.c_uint32]
    sec.seccomp_init.restype = c.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = c.c_int
    sec.seccomp_rule_add.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint]
    sec.seccomp_rule_add.restype = c.c_int
    sec.seccomp_load.argtypes = [c.c_void_p]
    sec.seccomp_load.restype = c.c_int
    sec.seccomp_release.argtypes = [c.c_void_p]
    sec.seccomp_release.restype = None
    ctx = sec.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("scanner process filter unavailable")
    denied = set()
    try:
        for name in _DENIED:
            nr = sec.seccomp_syscall_resolve_name(name.encode("ascii"))
            if nr < 0:  # architecture-specific syscall absent on this ABI
                continue
            if nr not in denied:
                if sec.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0) != 0:
                    raise RuntimeError("scanner process filter rule unavailable")
                denied.add(nr)
        if sec.seccomp_syscall_resolve_name(b"socket") not in denied:
            raise RuntimeError("mandatory scanner socket restriction unavailable")
        if sec.seccomp_load(ctx) != 0:
            raise RuntimeError("scanner process filter installation failed")
    finally:
        sec.seccomp_release(ctx)


if __name__ == "__main__":
    try:
        # This program is launched only by scan_file with an exclusive generated
        # path. It cannot request that an arbitrary executable be launched.
        restrict_network()
        os.execv("/usr/bin/clamscan", ["/usr/bin/clamscan", *sys.argv[1:]])
    except Exception:
        # No paths, content or environment values in diagnostics; gate treats
        # this exit as inconclusive and does not release the file.
        raise SystemExit(2)
