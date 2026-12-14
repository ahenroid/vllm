# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write candidate source to a private directory and import it as a module.

Candidates are written to real files because Triton's JIT reads kernel source
through `inspect.getsource()`. The directory is created per process with
`tempfile.mkdtemp` (mode 0700) unless `LIVE_ENGINE_RECONFIG_MOD_DIR` names one,
which must be owned by the current user and not writable by group or others.
A process removes its directory when it exits, and the next one removes those
of processes that were killed.
"""

import importlib.util
import os
import shutil
import stat
import sys
import tempfile
import types
from multiprocessing.util import Finalize

_dir: str | None = None
_PREFIX = "live_engine_reconfig_mods_"


def _remove_stale_dirs() -> None:
    """Remove this user's candidate directories whose process is gone. Engine
    cores are usually SIGKILLed at server shutdown, before any cleanup runs."""
    try:
        entries = list(os.scandir(tempfile.gettempdir()))
    except OSError:
        return
    for entry in entries:
        pid = entry.name.removeprefix(_PREFIX).split("_")[0]
        if not entry.name.startswith(_PREFIX) or not pid.isdigit():
            continue
        try:
            st = entry.stat(follow_symlinks=False)
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
                continue
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(entry.path, ignore_errors=True)
        except OSError:
            continue


def mod_dir() -> str:
    global _dir
    if _dir is not None:
        return _dir
    d = os.environ.get("LIVE_ENGINE_RECONFIG_MOD_DIR")
    if d:
        os.makedirs(d, mode=0o700, exist_ok=True)
        st = os.lstat(d)
        if (
            not stat.S_ISDIR(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            raise PermissionError(
                f"LIVE_ENGINE_RECONFIG_MOD_DIR={d} must be a directory owned by this "
                "user and not writable by group or others"
            )
    else:
        _remove_stale_dirs()
        d = tempfile.mkdtemp(prefix=f"{_PREFIX}{os.getpid()}_")
        # Engine cores and workers are multiprocessing children, which leave
        # through os._exit and skip atexit; multiprocessing runs this first.
        Finalize(None, shutil.rmtree, (d,), {"ignore_errors": True}, exitpriority=0)
    _dir = os.path.realpath(d)
    return _dir


def check_name(name: str) -> None:
    """Refuse names that are not plain identifiers, name a standard module, or
    would replace a module imported from outside the candidate directory."""
    if not name.isidentifier():
        raise ValueError(f"candidate name must be a Python identifier: {name!r}")
    if name in sys.stdlib_module_names:
        raise ValueError(f"candidate name {name!r} shadows a standard module")
    existing = sys.modules.get(name)
    if existing is not None:
        f = getattr(existing, "__file__", None) or ""
        if not f or os.path.dirname(os.path.realpath(f)) != mod_dir():
            raise ValueError(f"candidate name {name!r} shadows an imported module")


def write(name: str, src: str, tag: str) -> str:
    """Write `src` as `<name>_<tag>.py` in the candidate directory."""
    check_name(name)
    path = os.path.join(mod_dir(), f"{name}_{tag}.py")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(src)
    return path


def load(name: str, src: str, tag: str) -> tuple[types.ModuleType, str]:
    """Write `src` and import it as module `name`."""
    path = write(name, src, tag)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    # Compiled from `src`, not imported: a rewrite of the same file within one
    # second and at the same size would otherwise load a stale bytecode cache.
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod, path
