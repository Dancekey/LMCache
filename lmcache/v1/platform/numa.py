# SPDX-License-Identifier: Apache-2.0
"""CPU-side NUMA placement shared by accelerator backends."""

# Standard
import ctypes
import mmap
import os
import sys

# Third Party
import torch

# First Party
from lmcache.v1.common.system_detection import PIN_CHUNK_BYTES

_MPOL_BIND = 2
_MAX_RUN_BYTES = 1 << 30


def _load_mbind() -> ctypes.CDLL:
    if sys.platform != "linux":
        raise RuntimeError("NUMA placement requires Linux")
    lib = ctypes.CDLL("libnuma.so.1", use_errno=True)
    lib.mbind.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_ulong,
        ctypes.c_uint,
    ]
    lib.mbind.restype = ctypes.c_long
    return lib


def alloc_numa_buffer(sizes: dict[int, int], alignment: int) -> torch.Tensor:
    """Reserve a contiguous anonymous tensor with per-node Linux memory policies.

    Args:
        sizes: Allowed node IDs and positive whole registration-chunk quotas.
        alignment: Required power-of-two alignment of the tensor base.

    Returns:
        A flat CPU byte tensor owning the backing mapping.

    Raises:
        ValueError: Invalid alignment, node ID or quota size.
        RuntimeError: The platform lacks NUMA policy support.
        OSError: Mapping or binding a subrange failed.
    """
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("Expected power-of-two alignment")
    if not sizes or any(
        node < 0 or size <= 0 or size % PIN_CHUNK_BYTES for node, size in sizes.items()
    ):
        raise ValueError("Expected positive whole pin chunks per NUMA node")
    lib = _load_mbind()
    total = sum(sizes.values())
    pad = max(0, alignment - mmap.PAGESIZE)
    # ACCESS_COPY creates a private writable mapping. Only the lazy pin
    # worker should fault in pages beyond the initial prefix.
    region = mmap.mmap(-1, total + pad, access=mmap.ACCESS_COPY)
    try:
        base = ctypes.addressof(ctypes.c_char.from_buffer(region))
        offset = -base % alignment
        ptr = base + offset
        bits = ctypes.sizeof(ctypes.c_ulong) * 8
        # Alternate runs of at most 1 GiB in proportion to each quota. Keep
        # policy boundaries on pin chunks so a background pin never straddles one.
        rounds = 1
        if len(sizes) > 1:
            rounds = (max(sizes.values()) + _MAX_RUN_BYTES - 1) // _MAX_RUN_BYTES
        for step in range(rounds):
            for node, size in sizes.items():
                chunks = size // PIN_CHUNK_BYTES
                start = step * chunks // rounds
                end = (step + 1) * chunks // rounds
                length = (end - start) * PIN_CHUNK_BYTES
                if not length:
                    continue
                mask = (ctypes.c_ulong * (node // bits + 1))()
                mask[node // bits] = 1 << (node % bits)
                if lib.mbind(ptr, length, _MPOL_BIND, mask, len(mask) * bits, 0):
                    error = ctypes.get_errno()
                    raise OSError(error, f"mbind node {node}: {os.strerror(error)}")
                ptr += length
        # frombuffer keeps the mapping alive for all outstanding tensor views.
        return torch.frombuffer(region, dtype=torch.uint8, count=total, offset=offset)
    except BaseException:
        region.close()
        raise
