"""Keep a campaign exclusively locked until its active trainer exits."""

import os
import subprocess
from contextlib import contextmanager


@contextmanager
def campaign_lock(path):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        )
        create.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        # Share mode zero holds the lock until every inherited handle closes.
        handle = create(str(path), 0x80000000, 0, None, 4, 0x80, None)
        if handle == ctypes.c_void_p(-1).value:
            error = ctypes.get_last_error()
            if error in (32, 33):
                raise ValueError(f"Campaign is already active: {path.parent}")
            raise ctypes.WinError(error)
        try:
            yield handle
        finally:
            kernel.CloseHandle(handle)
    else:
        import fcntl

        with path.open("ab") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Campaign is already active: {path.parent}") from exc
            # Closing this descriptor leaves the lock held by any surviving trainer.
            yield handle.fileno()


def start_trainer(command, stdout, stderr, lock, *, env=None):
    options = {"stdout": stdout, "stderr": stderr, "stdin": subprocess.DEVNULL}
    if env is not None:
        options["env"] = env
    if os.name != "nt":
        return subprocess.Popen(
            command, **options, pass_fds=(lock,), start_new_session=True
        )

    startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [lock]})
    os.set_handle_inheritable(lock, True)
    try:
        return subprocess.Popen(
            command,
            **options,
            startupinfo=startup,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
    finally:
        os.set_handle_inheritable(lock, False)
