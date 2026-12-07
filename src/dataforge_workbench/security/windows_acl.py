"""Windows owner-SID verification and owner-only DACL enforcement."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

_SE_FILE_OBJECT = 1
_OWNER_SECURITY_INFORMATION = 0x00000001
_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_TOKEN_OWNER = 4
_PROTECTED_DACL_MASK = 0x80000004  # DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION
_SDDL_REVISION_1 = 1
_ERROR_INSUFFICIENT_BUFFER = 122


class _SidAndAttributes(ctypes.Structure):
    _fields_ = [
        ("Sid", ctypes.c_void_p),
        ("Attributes", wintypes.DWORD),
    ]


class _TokenOwner(ctypes.Structure):
    _fields_ = [("Owner", ctypes.c_void_p)]


def _win32_security_apis():
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p

    advapi.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi.OpenProcessToken.restype = wintypes.BOOL

    advapi.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi.GetTokenInformation.restype = wintypes.BOOL

    advapi.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi.GetNamedSecurityInfoW.restype = wintypes.DWORD

    advapi.EqualSid.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    advapi.EqualSid.restype = wintypes.BOOL

    advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW.restype = wintypes.BOOL

    advapi.SetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p]
    advapi.SetFileSecurityW.restype = wintypes.BOOL

    return advapi, kernel


def _query_token_buffer(advapi, token: wintypes.HANDLE, info_class: int) -> ctypes.Array[ctypes.c_ubyte]:
    required = wintypes.DWORD(0)
    advapi.GetTokenInformation(token, info_class, None, 0, ctypes.byref(required))
    err = ctypes.get_last_error()
    if required.value <= 0 or (err not in (0, _ERROR_INSUFFICIENT_BUFFER)):
        raise OSError(f"Cannot query current process token info class {info_class} size (winerror={err})")
    token_buf = (ctypes.c_ubyte * required.value)()
    if not advapi.GetTokenInformation(token, info_class, token_buf, required.value, ctypes.byref(required)):
        raise OSError(f"Cannot read current process token info class {info_class}")
    return token_buf


def verify_windows_owner_sid(path: Path) -> None:
    """Verify that *path* is owned by the current process user SID or default token owner SID."""
    advapi, kernel = _win32_security_apis()

    token = wintypes.HANDLE()
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
        raise OSError("Cannot open current process token to verify owner SID")
    sec_desc = ctypes.c_void_p()
    try:
        user_buf = _query_token_buffer(advapi, token, _TOKEN_USER)
        current_sid = _SidAndAttributes.from_buffer(user_buf).Sid

        owner_sid = ctypes.c_void_p()
        rc = advapi.GetNamedSecurityInfoW(
            str(path),
            _SE_FILE_OBJECT,
            _OWNER_SECURITY_INFORMATION,
            ctypes.byref(owner_sid),
            None,
            None,
            None,
            ctypes.byref(sec_desc),
        )
        if rc != 0:
            raise OSError(f"Cannot query Windows owner SID for {path} (winerror={rc})")
        if owner_sid.value and current_sid and advapi.EqualSid(current_sid, owner_sid):
            return
        # Elevated Administrator tokens assign newly created objects to TokenOwner
        # (typically BUILTIN\\Administrators) rather than TokenUser.
        owner_buf = _query_token_buffer(advapi, token, _TOKEN_OWNER)
        default_owner_sid = _TokenOwner.from_buffer(owner_buf).Owner
        if owner_sid.value and default_owner_sid and advapi.EqualSid(default_owner_sid, owner_sid):
            return
        raise PermissionError(f"Refusing to apply secret ACL to path not owned by current user: {path}")
    finally:
        if sec_desc.value:
            kernel.LocalFree(sec_desc)
        if token.value:
            kernel.CloseHandle(token)


def restrict_windows_secret_acl(path: Path, *, directory: bool = False) -> None:
    """Verify owner SID and replace inherited/public grants with a protected owner-only DACL."""
    target = Path(path)
    verify_windows_owner_sid(target)
    advapi, kernel = _win32_security_apis()
    descriptor = ctypes.c_void_p()
    inheritance = "OICI" if directory else ""
    if not advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        f"D:P(A;{inheritance};FA;;;OW)",
        _SDDL_REVISION_1,
        ctypes.byref(descriptor),
        None,
    ):
        raise OSError("Cannot construct owner-only secret ACL")
    try:
        if not advapi.SetFileSecurityW(str(target), _PROTECTED_DACL_MASK, descriptor):
            raise OSError("Cannot enforce owner-only secret ACL")
    finally:
        if descriptor.value:
            kernel.LocalFree(descriptor)
