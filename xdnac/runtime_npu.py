# SPDX-License-Identifier: Apache-2.0
"""ctypes bindings of the XDNA1 NPU runtime library (runtime/libxdnac_rt.so)."""
from __future__ import annotations

import ctypes
import os
from typing import Optional

from .device import NPU1_PCI_IDS, TESTED_FIRMWARE, check_npu_device, default_accel_device  # noqa: F401


class _GraphStats(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("npu_ioctl_ms", ctypes.c_double),
        ("bo_sync_ms", ctypes.c_double),
        ("pack_im2col_ms", ctypes.c_double),
        ("epilogue_ms", ctypes.c_double),
        ("other_ops_ms", ctypes.c_double),
        ("ert_chunks_run", ctypes.c_int32),
        ("npu_tiles_run", ctypes.c_int32),
    ]


def _load_rt_lib() -> ctypes.CDLL:
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "libxdnac_rt.so")
    lib = ctypes.CDLL(so_path)
    lib.xdnac_graph_create.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_size_t, ctypes.c_int32,
        ctypes.c_size_t,
    ]
    lib.xdnac_graph_create.restype = ctypes.c_void_p
    lib.xdnac_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.xdnac_graph_add_tensor.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_size_t,
    ]
    lib.xdnac_graph_add_conv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_size_t,
    ]
    lib.xdnac_graph_add_conv.restype = ctypes.c_int32
    lib.xdnac_graph_add_conv_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
    ]
    lib.xdnac_graph_add_conv_chunk.restype = ctypes.c_int
    lib.xdnac_graph_add_add.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_add_concat.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_add_slice.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.xdnac_graph_add_pool.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_add_upsample.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.xdnac_graph_tensor_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.xdnac_graph_tensor_ptr.restype = ctypes.c_void_p
    lib.xdnac_graph_execute.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GraphStats)]
    lib.xdnac_graph_execute.restype = ctypes.c_int
    return lib


_RT_LIB: Optional[ctypes.CDLL] = None


def get_rt_lib() -> ctypes.CDLL:
    global _RT_LIB
    if _RT_LIB is None:
        _RT_LIB = _load_rt_lib()
    return _RT_LIB
