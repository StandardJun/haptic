"""Runtime tuning must stay process-local and honor existing CPU restrictions."""
import json
import os
import subprocess
import sys

import pytest

from contact import runtime


def test_performance_selection_uses_topology_and_respects_restrictions():
    cpus = [dict(group=0, logical=i, efficiency_class=eff, flags=flags)
            for i, eff, flags in [(0, 0, 0), (3, 0, 0), (5, 1, 0), (7, 1, 2), (9, 1, 6)]]
    assert runtime._performance_mask(cpus, (1 << 10)-1) == (1 << 5) | (1 << 9)
    assert runtime._performance_mask(cpus, (1 << 5) | 1) == 1 << 5
    assert runtime._performance_mask(cpus, (1 << 3) | 1) is None
    assert runtime._performance_mask(cpus, 0) is None


def test_unavailable_cpu_api_falls_back_without_breaking_the_server(monkeypatch):
    monkeypatch.setattr(runtime.os, "name", "nt")
    def unavailable():
        raise OSError("CPU policy is not available")
    monkeypatch.setattr(runtime, "_windows_performance_cpus", unavailable)
    assert runtime.configure_cpu_policy()["reason"] == "unavailable"
    assert runtime.configure_cpu_policy("system")["reason"] == "requested"


def test_library_import_keeps_math_environment_and_cli_respects_user_override():
    env = os.environ.copy()
    for name in runtime.MATH_THREAD_VARIABLES:
        env.pop(name, None)
    code = """
import json, os
import contact.interactive_organ
from contact.runtime import MATH_THREAD_VARIABLES, configure_cli_math_threads
before = {name: os.environ.get(name) for name in MATH_THREAD_VARIABLES}
os.environ['OPENBLAS_NUM_THREADS'] = '3'
configure_cli_math_threads()
print(json.dumps({'before':before, 'after':{name:os.environ[name] for name in MATH_THREAD_VARIABLES}}))
"""
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, timeout=30)
    values = json.loads(result.stdout)
    assert all(value is None for value in values["before"].values())
    assert values["after"] == {name: "3" if name == "OPENBLAS_NUM_THREADS" else "1" for name in runtime.MATH_THREAD_VARIABLES}


@pytest.mark.skipif(os.name != "nt", reason="Windows affinity integration")
def test_real_cpu_policy_matches_the_child_process_affinity():
    code = """
import ctypes as ct, json
from ctypes import wintypes as wt
from contact.runtime import configure_cpu_policy
k = ct.WinDLL('kernel32', use_last_error=True)
k.GetCurrentProcess.restype = wt.HANDLE
k.GetProcessAffinityMask.argtypes = [wt.HANDLE, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
k.GetProcessAffinityMask.restype = wt.BOOL
def mask():
    value, system = ct.c_size_t(), ct.c_size_t()
    assert k.GetProcessAffinityMask(k.GetCurrentProcess(), ct.byref(value), ct.byref(system))
    return value.value
before = mask()
info = configure_cpu_policy()
print(json.dumps({'before':before, 'after':mask(), 'info':info}))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=30)
    values = json.loads(result.stdout)
    info = values["info"]
    assert values["after"] & values["before"] == values["after"]
    assert values["after"] > 0
    if info["status"] == "performance":
        assert values["after"] == info["affinity_mask"]
        assert values["before"] == info["previous_affinity_mask"]
        assert sum(1 << i for i in info["logical_cpus"]) == values["after"]
    else:
        assert values["after"] == values["before"]
