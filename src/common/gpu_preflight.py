"""Portable CUDA pre-flight check using `nvidia-smi`."""
from __future__ import annotations

import subprocess
import time


def query_gpu_memory() -> dict[int, int]:
    """Return `{gpu_index: memory_used_mib}` via `nvidia-smi`."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus: dict[int, int] = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        idx_s, mem_s = [part.strip() for part in line.split(",")[:2]]
        gpus[int(idx_s)] = int(mem_s)
    return gpus


def check_gpus(
    requested: list[int] | None = None,
    max_own: int = 4,
    max_idle_mib: int = 200,
    n_needed: int = 1,
    verify_stable_sec: int = 0,
) -> list[int]:
    """Verify requested or available CUDA devices have `< max_idle_mib` MiB allocated."""
    def _once() -> list[int]:
        gpus = query_gpu_memory()
        if requested is not None:
            for idx in requested:
                if idx not in gpus:
                    raise RuntimeError(f"Requested GPU {idx} not found (available: {sorted(gpus)}).")
                if gpus[idx] >= max_idle_mib:
                    raise RuntimeError(f"Requested GPU {idx} is busy ({gpus[idx]} MiB >= {max_idle_mib} MiB).")
            chosen = sorted(set(requested))
        else:
            free = [idx for idx, mem in sorted(gpus.items()) if mem < max_idle_mib]
            if len(free) < n_needed:
                raise RuntimeError(f"Need {n_needed} idle GPU(s) (<{max_idle_mib} MiB), found {free}.")
            chosen = free[:n_needed]
        if len(chosen) > max_own:
            raise RuntimeError(f"Requested {len(chosen)} GPUs exceeds max_own={max_own}.")
        return chosen

    chosen = _once()
    if verify_stable_sec > 0:
        time.sleep(verify_stable_sec)
        chosen2 = _once()
        if not set(chosen).issubset(set(chosen2)):
            raise RuntimeError(f"GPU(s) {chosen} became busy during stability check.")
    return chosen
