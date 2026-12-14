# SPDX-License-Identifier: Apache-2.0
"""Tagged DRAM NUMA placement through the MP CLI and L1 manager."""

# Standard
from pathlib import Path
from unittest.mock import MagicMock, Mock
import json
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.system_detection import resolve_numa_sizes
from lmcache.v1.distributed.config import (
    L1MemoryManagerConfig,
    l1_exposes_single_memory_region,
    parse_args,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager
import lmcache.v1.distributed.config as config
import lmcache.v1.server_common.memory.allocators.lazy_memory_allocator as lazy

CHUNK = 1 << 26


def _parse(**options: object) -> L1MemoryManagerConfig:
    pool = {"type": "DRAM", "tag": "dram", "size_gb": 1, **options}
    args = ["--eviction-policy", "LRU", "--l1-manager", json.dumps(pool)]
    return parse_args(args).l1_manager_config.memory_config


def test_cli_keeps_one_contiguous_l1_and_releases_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = Mock(is_pin_supported=True)
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", Mock(is_available=lambda: False))
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    backing = torch.empty(2 * CHUNK + 4096, dtype=torch.uint8)
    start = -backing.data_ptr() % 4096
    buffer = backing[start : start + 2 * CHUNK]
    reserve = Mock(return_value=buffer)
    monkeypatch.setattr(lazy, "alloc_numa_buffer", reserve)
    pool = _parse(size_gb=0.125, numa_sizes_gb={"0": 0.0625, "1": 0.0625})
    manager = L1MemoryManager(pool)
    try:
        desc = manager.get_l1_memory_desc()
        assert desc.ptr == buffer.data_ptr()
        assert desc.size == desc.stable_registration_size == 2 * CHUNK
        reserve.assert_called_once_with({0: CHUNK, 1: CHUNK}, 4096)
    finally:
        manager.close()
    spec.unpin_memory.assert_called_once_with(buffer.data_ptr())
    with pytest.raises(RuntimeError, match="closed"):
        manager.get_l1_memory_desc()


def test_auto_publishes_only_the_registered_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Hold the second pin in flight while inspecting the initial descriptor."""
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    for node in (0, 1):
        (tmp_path / str(node)).mkdir()
        (tmp_path / str(node) / "numa_node").write_text(str(node))
    device = MagicMock()
    device.current_device.return_value = 1
    device.device_count.return_value = 2
    spec = Mock(is_pin_supported=True)
    waiting, resume, committed = threading.Event(), threading.Event(), threading.Event()
    backing = torch.empty(3 * CHUNK + 4096, dtype=torch.uint8)
    start = -backing.data_ptr() % 4096
    buffer = backing[start : start + 3 * CHUNK]
    reserve = Mock(return_value=buffer)

    def pin(ptr: int, size: int, flags: int) -> bool:
        if ptr == buffer.data_ptr() + CHUNK:
            waiting.set()
            return resume.wait(5)
        return True

    spec.pin_memory.side_effect = pin
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", device)
    monkeypatch.setattr(lazy, "device_ops", Mock(get_gpu_pci_bus_id=str))
    monkeypatch.setattr(lazy, "alloc_numa_buffer", reserve)
    original = lazy.AddressManager.sbrk

    def publish(addresses: lazy.AddressManager, size: int) -> None:
        original(addresses, size)
        committed.set()

    monkeypatch.setattr(lazy.AddressManager, "sbrk", publish)
    manager = L1MemoryManager(
        _parse(size_gb=0.1875, init_size_gb=0.0625, numa_sizes_gb="auto")
    )
    try:
        assert waiting.wait(5)
        reserve.assert_called_once_with({0: 2 * CHUNK, 1: CHUNK}, 4096)
        assert manager.get_l1_memory_desc().stable_registration_size == CHUNK
        resume.set()
        assert committed.wait(5)
        assert manager.get_l1_memory_desc().stable_registration_size == 3 * CHUNK
    finally:
        resume.set()
        manager.close()
    device.set_device.assert_called_once_with(1)
    device.synchronize.assert_called_once_with(1)
    assert spec.unpin_memory.call_count == 3


def test_selector_and_legacy_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=True))
    assert _parse().numa_sizes is None
    assert _parse(numa_sizes_gb="auto").numa_sizes == "auto"
    assert _parse(numa_sizes_gb={"0": 0.25, "2": 0.75}).numa_sizes == {
        0: 4 * CHUNK,
        2: 12 * CHUNK,
    }
    placed = '{"type":"DRAM","tag":"a","size_gb":1,"numa_sizes_gb":"auto"}'
    other = '{"type":"DRAM","tag":"b","size_gb":1}'
    args = ["--eviction-policy", "LRU", "--l1-manager", placed]
    assert l1_exposes_single_memory_region(parse_args(args))
    pools = parse_args([*args, "--l1-manager", other]).l1_manager_configs
    assert [pool.memory_config.numa_sizes for pool in pools] == ["auto", None]


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        "on",
        {"-1": 1},
        {"01": 1},
        {"1": True},
        {"1": -1},
        {"1": float("nan")},
        {"0": 0.5},
        {"0": 0.1, "2": 0.9},
    ],
)
def test_invalid_quotas(monkeypatch: pytest.MonkeyPatch, value: object) -> None:
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=True))
    with pytest.raises(ValueError, match="numa_sizes_gb must"):
        _parse(numa_sizes_gb=value)


def test_reject_unsupported_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=False))
    with pytest.raises(ValueError, match="numa_sizes_gb requires"):
        _parse(numa_sizes_gb="auto")
    with pytest.raises(ValueError, match="numa_sizes_gb requires"):
        _parse(numa_sizes_gb={"0": 1}, use_lazy=False)
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=True))
    with pytest.raises(ValueError, match="align_bytes"):
        _parse(numa_sizes_gb="auto", align_bytes=2 * CHUNK)


def test_auto_weights_visible_devices_and_filters_mems(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1,4\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    # Synthetic PCI directory names also work on filesystems without ':'.
    ids = [f"device{i}" for i in range(4)]
    for pci, node in zip(ids, [0, 0, 2, 4], strict=True):
        (tmp_path / pci).mkdir()
        (tmp_path / pci / "numa_node").write_text(str(node))
    assert resolve_numa_sizes("auto", 8 * CHUNK, CHUNK, lambda: 4, ids.__getitem__) == {
        0: 5 * CHUNK,
        4: 3 * CHUNK,
    }
    with pytest.raises(ValueError, match="allowed"):
        resolve_numa_sizes({2: CHUNK}, CHUNK, CHUNK, Mock(), Mock())
    with pytest.raises(RuntimeError, match="PCI"):
        resolve_numa_sizes("auto", CHUNK, CHUNK, lambda: 1, lambda _: None)


def test_failed_registration_preserves_prefix_and_close_can_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed = threading.Event()
    spec = Mock(is_pin_supported=True)

    def pin(ptr: int, size: int, flags: int) -> bool:
        if spec.pin_memory.call_count == 3:
            failed.set()
            return False
        return True

    spec.pin_memory.side_effect = pin
    spec.unpin_memory.side_effect = [False, True, True]
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", Mock(is_available=lambda: False))
    monkeypatch.setattr(lazy, "resolve_numa_sizes", Mock(return_value={0: 4 * CHUNK}))
    backing = torch.empty(4 * CHUNK + 4096, dtype=torch.uint8)
    offset = -backing.data_ptr() % 4096
    buf = backing[offset : offset + 4 * CHUNK]
    monkeypatch.setattr(lazy, "alloc_numa_buffer", Mock(return_value=buf))
    pool = _parse(size_gb=0.25, init_size_gb=0.0625, numa_sizes_gb={"0": 0.25})
    manager = L1MemoryManager(pool)
    assert failed.wait(5)
    with pytest.raises(RuntimeError, match="unpin"):
        manager.close()
    assert manager.get_l1_memory_desc().stable_registration_size == 2 * CHUNK
    manager.close()
    manager.close()
    assert [c.args[0] - buf.data_ptr() for c in spec.unpin_memory.call_args_list] == [
        CHUNK,
        CHUNK,
        0,
    ]
    spec.pin_memory.side_effect = None
    spec.pin_memory.return_value = False
    with pytest.raises(RuntimeError, match="pin"):
        L1MemoryManager(pool)
