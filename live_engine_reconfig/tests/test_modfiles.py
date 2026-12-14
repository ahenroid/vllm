# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import multiprocessing
import os
import stat
import subprocess
import tempfile

import pytest

from live_engine_reconfig import modfiles


@pytest.fixture
def fresh_dir(monkeypatch):
    monkeypatch.setattr(modfiles, "_dir", None)
    monkeypatch.delenv("LIVE_ENGINE_RECONFIG_MOD_DIR", raising=False)
    yield
    modfiles._dir = None


def test_default_dir_is_private(fresh_dir):
    mod, path = modfiles.load("cand_test_private", "X = 1\n", "t")
    assert mod.X == 1
    d = os.path.dirname(path)
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert os.path.basename(d).startswith("live_engine_reconfig_mods_")


def _make_dir(queue):
    modfiles._dir = None
    queue.put(modfiles.mod_dir())


def test_default_dir_removed_when_multiprocessing_child_exits(fresh_dir):
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    child = ctx.Process(target=_make_dir, args=(queue,))
    child.start()
    d = queue.get(timeout=30)
    child.join(30)
    assert child.exitcode == 0
    assert os.path.basename(d).startswith("live_engine_reconfig_mods_")
    assert not os.path.exists(d)


def test_new_dir_removes_dirs_of_dead_processes(fresh_dir, monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    dead = subprocess.Popen(["true"])
    dead.wait()
    stale = tmp_path / f"live_engine_reconfig_mods_{dead.pid}_x"
    live = tmp_path / f"live_engine_reconfig_mods_{os.getpid()}_x"
    other = tmp_path / "live_engine_reconfig_mods_x"
    link = tmp_path / f"live_engine_reconfig_mods_{dead.pid}_link"
    for d in (stale, live, other):
        d.mkdir()
    link.symlink_to(live)
    d = modfiles.mod_dir()
    assert not stale.exists()
    assert live.exists() and other.exists() and link.is_symlink()
    assert os.path.basename(d).startswith(f"live_engine_reconfig_mods_{os.getpid()}_")


def test_rewrite_of_same_file_loads_new_source(fresh_dir):
    modfiles.load("cand_test_rewrite", "X = 1\ndef f():\n    return 1\n", "t")
    mod, path = modfiles.load(
        "cand_test_rewrite", "X = 2\ndef f():\n    return 2\n", "t"
    )
    assert mod.X == 2
    assert "return 2" in inspect.getsource(mod.f)
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]


@pytest.mark.parametrize("name", ["../x", "a.b", "a-b", "", "1x"])
def test_refuses_non_identifiers(fresh_dir, name):
    with pytest.raises(ValueError, match="identifier"):
        modfiles.check_name(name)


@pytest.mark.parametrize("name", ["os", "json", "ctypes"])
def test_refuses_standard_modules(fresh_dir, name):
    with pytest.raises(ValueError, match="standard module"):
        modfiles.check_name(name)


def test_refuses_shadowing_an_imported_module(fresh_dir):
    with pytest.raises(ValueError, match="shadows an imported module"):
        modfiles.check_name("pytest")


def test_env_dir_must_be_private(fresh_dir, monkeypatch, tmp_path):
    d = tmp_path / "mods"
    d.mkdir(mode=0o777)
    os.chmod(d, 0o777)
    monkeypatch.setenv("LIVE_ENGINE_RECONFIG_MOD_DIR", str(d))
    with pytest.raises(PermissionError):
        modfiles.mod_dir()


def test_env_dir_must_not_be_a_symlink(fresh_dir, monkeypatch, tmp_path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv("LIVE_ENGINE_RECONFIG_MOD_DIR", str(link))
    with pytest.raises(PermissionError):
        modfiles.mod_dir()


def test_env_dir_is_created_private(fresh_dir, monkeypatch, tmp_path):
    d = tmp_path / "new" / "mods"
    monkeypatch.setenv("LIVE_ENGINE_RECONFIG_MOD_DIR", str(d))
    _, path = modfiles.load("cand_test_env", "X = 3\n", "t")
    assert os.path.dirname(path) == os.path.realpath(d)
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
