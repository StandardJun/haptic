"""Process-local scheduling for the interactive CPU FEM server."""
from __future__ import annotations

import os
import struct

MATH_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def configure_cli_math_threads():
    """Call before NumPy/SciPy imports; keep explicit user choices."""
    for name in MATH_THREAD_VARIABLES:
        os.environ.setdefault(name, "1")


def _performance_mask(cpus, allowed_mask):
    # EfficiencyClass increases with performance. Respect inherited affinity
    # and CPUs reserved for other processes; never assume P cores are 0..7.
    usable = [c for c in cpus if c["group"] == 0 and allowed_mask & (1 << c["logical"])
              and not (c["flags"] & 2 and not c["flags"] & 4)]
    classes = {c["efficiency_class"] for c in usable}
    if len(classes) < 2:
        return None
    fastest = max(classes)
    return sum(1 << c["logical"] for c in usable if c["efficiency_class"] == fastest)


def _windows_performance_cpus():
    import ctypes as ct
    from ctypes import wintypes as wt

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    def api(name, restype, *argtypes):
        fn = getattr(kernel, name)
        fn.restype, fn.argtypes = restype, list(argtypes)
        return fn

    process = api("GetCurrentProcess", wt.HANDLE)()
    # On >64-CPU machines a single affinity mask would silently drop groups.
    if api("GetActiveProcessorGroupCount", wt.WORD)() != 1:
        return {"status": "system", "reason": "multiple_processor_groups"}
    get_sets = api("GetProcessDefaultCpuSets", wt.BOOL, wt.HANDLE, wt.LPVOID, wt.ULONG, ct.POINTER(wt.ULONG))
    count = wt.ULONG()
    ok = get_sets(process, None, 0, ct.byref(count))
    if count.value:
        return {"status": "system", "reason": "explicit_cpu_sets"}
    if not ok:
        raise ct.WinError(ct.get_last_error())

    get_affinity = api("GetProcessAffinityMask", wt.BOOL, wt.HANDLE, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t))
    original, system = ct.c_size_t(), ct.c_size_t()
    if not get_affinity(process, ct.byref(original), ct.byref(system)):
        raise ct.WinError(ct.get_last_error())
    get_cpus = api("GetSystemCpuSetInformation", wt.BOOL, wt.LPVOID, wt.ULONG,
                   ct.POINTER(wt.ULONG), wt.HANDLE, wt.ULONG)
    needed = wt.ULONG()
    get_cpus(None, 0, ct.byref(needed), process, 0)
    if not needed.value:
        raise ct.WinError(ct.get_last_error())
    buffer = ct.create_string_buffer(needed.value)
    if not get_cpus(buffer, len(buffer), ct.byref(needed), process, 0):
        raise ct.WinError(ct.get_last_error())
    cpus, offset = [], 0
    while offset < needed.value:
        if offset+8 > needed.value:
            raise ValueError("Incomplete CPU information")
        size, kind = struct.unpack_from("<II", buffer, offset)
        if size < 8 or offset+size > needed.value:
            raise ValueError("Invalid CPU information size")
        if kind == 0:
            if size < 20:
                raise ValueError("Incomplete CPU set")
            values = struct.unpack_from("<IH6B", buffer, offset+8)
            cpus.append(dict(zip(("id", "group", "logical", "core", "cache", "numa", "efficiency_class", "flags"), values)))
        offset += size
    selected = _performance_mask(cpus, original.value)
    if selected is None:
        return {"status": "system", "reason": "no_mixed_available_cores", "affinity_mask": original.value}
    set_affinity = api("SetProcessAffinityMask", wt.BOOL, wt.HANDLE, ct.c_size_t)
    if not set_affinity(process, selected):
        raise ct.WinError(ct.get_last_error())
    return {"status": "performance", "affinity_mask": selected, "previous_affinity_mask": original.value,
            "logical_cpus": [c["logical"] for c in cpus if c["group"] == 0 and selected & (1 << c["logical"])]}


def configure_cpu_policy(policy="auto"):
    """Configure only this server process, falling back on unsupported hosts."""
    if policy not in ("auto", "system"):
        raise ValueError("CPU policy must be auto or system")
    if policy == "system" or os.name != "nt":
        return {"policy": policy, "status": "system", "reason": "requested" if policy == "system" else "not_windows"}
    try:
        return {"policy": policy, **_windows_performance_cpus()}
    except (OSError, AttributeError, ValueError) as exc:
        return {"policy": policy, "status": "system", "reason": "unavailable", "detail": str(exc)}
