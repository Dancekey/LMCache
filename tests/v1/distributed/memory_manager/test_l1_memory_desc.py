# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for L1 fixed-buffer registration descriptors."""

# Standard
from unittest.mock import Mock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.memory_manager import L1MemoryManager
from lmcache.v1.memory_management import AddressManager, MemoryAllocatorInterface
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)
import lmcache.v1.distributed.config as config
import lmcache.v1.distributed.memory_manager.l1_memory_manager as l1_memory_manager
import lmcache.v1.server_common.memory.allocators.lazy_memory_allocator as lazy

_ALIGN = 4096
_FINAL_SIZE = 16 * 1024


class _FakeAddressManager(AddressManager):
    def __init__(self, heap_size: int) -> None:
        self.heap_size = heap_size

    def get_heap_size(self) -> int:
        return self.heap_size


class _FakeMixedMemoryAllocator(MixedMemoryAllocator):
    def __init__(self, shm_name: str | None) -> None:
        self.buffer = torch.empty(_FINAL_SIZE, dtype=torch.uint8)
        self.shm_name = shm_name

    def close(self) -> None:
        pass


class _FakeLazyMemoryAllocator(LazyMemoryAllocator):
    def __init__(self, heap_size: int) -> None:
        self.buffer = torch.empty(_FINAL_SIZE, dtype=torch.uint8)
        self.address_manager = _FakeAddressManager(heap_size)
        self._pinned_prefix = _FINAL_SIZE

    def get_underlying_buffer(self) -> torch.Tensor:
        return self.buffer

    def get_address_manager(self) -> _FakeAddressManager:
        return self.address_manager

    def close(self) -> None:
        pass


def _make_manager(allocator: MemoryAllocatorInterface) -> L1MemoryManager:
    config = L1MemoryManagerConfig(
        size_in_bytes=_FINAL_SIZE,
        use_lazy=False,
        align_bytes=_ALIGN,
        shm_name="",
    )
    with patch.object(
        l1_memory_manager,
        "create_memory_allocator",
        return_value=allocator,
    ):
        return L1MemoryManager(config)


def test_anonymous_mixed_allocator_exposes_full_stable_range() -> None:
    manager = _make_manager(_FakeMixedMemoryAllocator(shm_name=None))
    try:
        desc = manager.get_l1_memory_desc()

        assert desc.size == _FINAL_SIZE
        assert desc.stable_registration_size == _FINAL_SIZE
    finally:
        manager.close()


def test_shm_mixed_allocator_exposes_no_stable_range() -> None:
    manager = _make_manager(_FakeMixedMemoryAllocator(shm_name="lmcache_l1_pool_test"))
    try:
        desc = manager.get_l1_memory_desc()

        assert desc.size == _FINAL_SIZE
        assert desc.stable_registration_size is None
    finally:
        manager.close()


@pytest.mark.parametrize(
    ("heap_size", "expected_stable_size"),
    [
        (0, None),
        (_FINAL_SIZE // 2, _FINAL_SIZE // 2),
        (_FINAL_SIZE * 2, _FINAL_SIZE),
    ],
)
def test_lazy_allocator_exposes_bounded_heap_snapshot(
    heap_size: int,
    expected_stable_size: int | None,
) -> None:
    manager = _make_manager(_FakeLazyMemoryAllocator(heap_size))
    try:
        desc = manager.get_l1_memory_desc()

        assert desc.size == _FINAL_SIZE
        assert desc.stable_registration_size == expected_stable_size
    finally:
        manager.close()


@pytest.mark.parametrize(
    ("results", "expected_prefix"),
    [
        ((True, True, True), 3 * _ALIGN),
        ((False, True, True), None),
        ((True, False, True), _ALIGN),
        ((True, True, False), 2 * _ALIGN),
    ],
)
def test_lazy_registration_stops_at_first_failed_pin(
    monkeypatch: pytest.MonkeyPatch,
    results: tuple[bool, bool, bool],
    expected_prefix: int | None,
) -> None:
    """Keep fallback capacity while exposing only a contiguous pinned prefix."""
    spec = Mock(is_pin_supported=True)
    spec.pin_memory.side_effect = results
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(LazyMemoryAllocator, "PIN_CHUNK_SIZE", _ALIGN)
    monkeypatch.setattr(LazyMemoryAllocator, "COMMIT_SIZE", 2 * _ALIGN)
    manager = L1MemoryManager(
        L1MemoryManagerConfig(
            size_in_bytes=3 * _ALIGN, init_size_in_bytes=_ALIGN, use_lazy=True
        )
    )
    try:
        allocator = manager._allocator
        assert isinstance(allocator, LazyMemoryAllocator)
        allocator._expand_thread.join(timeout=5)
        assert not allocator._expand_thread.is_alive()
        desc = manager.get_l1_memory_desc()
        assert desc.size == allocator.get_address_manager().get_heap_size() == 3 * _ALIGN
        assert desc.stable_registration_size == expected_prefix
    finally:
        manager.close()
    assert spec.pin_memory.call_count == len(results)
    assert {c.args[0] for c in spec.unpin_memory.call_args_list} == {
        desc.ptr + i * _ALIGN for i, ok in enumerate(results) if ok
    }
