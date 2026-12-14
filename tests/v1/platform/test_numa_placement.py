# SPDX-License-Identifier: Apache-2.0
"""CPU checks for Linux placement and visible Ascend device numbering."""

# Standard
from types import SimpleNamespace
from unittest.mock import Mock
import ctypes

# Third Party
import pytest

# First Party
from lmcache.v1.platform import numa
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps


def test_contiguous_mapping_and_mask_above_word_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int, list[int]]] = []

    def bind(
        ptr: int, length: int, mode: int, mask: list[int], bits: int, flags: int
    ) -> int:
        assert mode == 2 and not flags
        assert bits == len(mask) * ctypes.sizeof(ctypes.c_ulong) * 8
        calls.append((ptr, length, list(mask)))
        return 0

    lib = Mock()
    lib.mbind.side_effect = bind
    monkeypatch.setattr(numa, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=lib))
    chunk = 1 << 26
    buf = numa.alloc_numa_buffer({1: chunk, 65: chunk}, 2 << 20)
    assert buf.numel() == 2 * chunk and buf.data_ptr() % (2 << 20) == 0
    assert calls[0] == (buf.data_ptr(), chunk, [2])
    assert calls[1][0:2] == (buf.data_ptr() + chunk, chunk)
    assert calls[1][2][-1] == 2 and not any(calls[1][2][:-1])
    buf[chunk - 1 : chunk + 1].fill_(7)
    assert buf[chunk - 1 : chunk + 1].tolist() == [7, 7]
    lib.mbind.side_effect = [0, -1]
    with pytest.raises(OSError, match="mbind node 1"):
        numa.alloc_numa_buffer({0: chunk, 1: chunk}, 4096)


def test_uneven_quotas_cover_one_range_and_spread_the_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Scale a pin chunk down to one page to exercise a large layout on CPU.
    chunk = 4096
    monkeypatch.setattr(numa, "PIN_CHUNK_BYTES", chunk)
    monkeypatch.setattr(numa, "_MAX_RUN_BYTES", 16 * chunk)
    monkeypatch.setattr(numa, "sys", SimpleNamespace(platform="linux"))
    lib = Mock()
    lib.mbind.return_value = 0
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=lib))
    quotas = {0: 16 * chunk, 2: 48 * chunk, 4: 32 * chunk}
    buf = numa.alloc_numa_buffer(quotas, chunk)
    counts = dict.fromkeys(quotas, 0)
    offset = 0
    for i, call in enumerate(lib.mbind.call_args_list):
        ptr, length, _, mask, _, _ = call.args
        assert ptr == buf.data_ptr() + offset
        assert length <= 16 * chunk and length % chunk == 0
        counts[mask[0].bit_length() - 1] += length
        offset += length
        if i == 2:
            assert all(counts.values()) and offset < buf.numel()
    assert offset == buf.numel() and counts == quotas


def test_npu_uses_physical_card_and_chip_for_pci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = Mock()
    dcmi = Mock()
    dcmi.dcmi_init.return_value = 0

    def physical(user: int, output: ctypes.c_void_p) -> int:
        assert user == 0
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 7
        return 0

    def lookup(card: ctypes.c_void_p, chip: ctypes.c_void_p, phy: int) -> int:
        assert phy == 7
        ctypes.cast(card, ctypes.POINTER(ctypes.c_int))[0] = 3
        ctypes.cast(chip, ctypes.POINTER(ctypes.c_int))[0] = 1
        return 0

    def pci(card: int, chip: int, info: ctypes.c_void_p) -> int:
        assert (card, chip) == (3, 1)
        data = ctypes.cast(info, ctypes.POINTER(ctypes.c_uint))
        data[4], data[5], data[6], data[7] = 0, 0xAF, 2, 1
        return 0

    runtime.aclrtGetPhyDevIdByUserDevId.side_effect = physical
    dcmi.dcmi_get_card_id_device_id_from_phyid.side_effect = lookup
    dcmi.dcmi_get_device_pcie_info_v2.side_effect = pci
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        Mock(
            side_effect={
                "libascendcl.so": runtime,
                "libdcmi.so": dcmi,
            }.__getitem__
        ),
    )
    ops = NpuDeviceOps()
    assert ops.get_gpu_pci_bus_id(0) == "0000:af:02.1"
    dcmi.dcmi_get_device_pcie_info_v2.side_effect = [1]
    with pytest.raises(RuntimeError, match="dcmi_get_device_pcie_info_v2"):
        ops.get_gpu_pci_bus_id(0)
