# SPDX-License-Identifier: Apache-2.0
"""Shared system topology types and per-pool placement."""

# Standard
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

THREAD_STATUS = Path("/proc/thread-self/status")
PCI_DEVICES = Path("/sys/bus/pci/devices")
NumaSizes = Literal["auto"] | dict[int, int]
PIN_CHUNK_BYTES = 1 << 26


def _allowed_nodes() -> set[int]:
    # Use the allocating thread's cpuset even when the server has no workers.
    for line in THREAD_STATUS.read_text().splitlines():
        if line.startswith("Mems_allowed_list:"):
            nodes: set[int] = set()
            for item in line.split(":", 1)[1].strip().split(","):
                low, _, high = item.partition("-")
                nodes.update(range(int(low), int(high or low) + 1))
            return nodes
    raise RuntimeError("Missing Mems_allowed_list in thread status")


@dataclass
class NUMAMapping:
    """Map a GPU index to its NUMA node."""

    gpu_to_numa_mapping: dict[int, int]


def resolve_numa_sizes(
    sizes: NumaSizes,
    total: int,
    chunk: int,
    device_count: Callable[[], int],
    pci_bus_id: Callable[[int], str | None],
) -> dict[int, int]:
    """Resolve placement for a single lazy pool before allocating its pages.

    Args:
        sizes: Exact byte quotas keyed by node or "auto" for device weighting.
        total: Pool size in bytes, rounded to whole registration chunks.
        chunk: Registration granularity in bytes.
        device_count: Number of visible accelerators.
        pci_bus_id: PCI domain, bus, device and function for a visible ordinal.

    Returns:
        Sorted, nonzero quotas on allowed nodes, in bytes.

    Raises:
        ValueError: Invalid quotas or no eligible memory nodes.
        RuntimeError: PCI locality cannot be determined.
        OSError: Kernel topology information cannot be read.
    """
    allowed = _allowed_nodes()
    if sizes != "auto":
        if (
            not sizes
            or any(
                type(node) is not int
                or node not in allowed
                or type(size) is not int
                or size <= 0
                or size % chunk
                for node, size in sizes.items()
            )
            or sum(sizes.values()) != total
        ):
            raise ValueError(
                "Expected exact positive chunk quotas on allowed NUMA nodes"
            )
        return dict(sorted(sizes.items()))

    mapping = NUMAMapping({})
    for device in range(device_count()):
        bus = pci_bus_id(device)
        if not bus:
            raise RuntimeError(
                f"No PCI address for device {device}. Set explicit numa_sizes_gb."
            )
        try:
            node = int((PCI_DEVICES / bus.lower() / "numa_node").read_text())
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot read PCI NUMA node for {bus}. Set explicit numa_sizes_gb."
            ) from exc
        if node < 0:
            raise RuntimeError(
                f"Unknown PCI NUMA node for {bus}. Set explicit numa_sizes_gb."
            )
        if node in allowed:
            mapping.gpu_to_numa_mapping[device] = node

    weights = Counter(mapping.gpu_to_numa_mapping.values())
    count = sum(weights.values())
    if not count:
        raise ValueError("No visible device on an allowed NUMA node")

    # Largest remainders preserve total capacity even for uneven GPU counts.
    chunks = total // chunk
    shares = {}
    remainders = {}
    for node in sorted(weights):
        shares[node], remainders[node] = divmod(chunks * weights[node], count)
    extra = chunks - sum(shares.values())
    for node in sorted(shares, key=lambda n: -remainders[n])[:extra]:
        shares[node] += 1
    return {node: units * chunk for node, units in shares.items() if units}
