# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Probe the cco symmetric arena's per-rank base pointers once, for non-FlyDSL kernels.

MegaMoE's FlyDSL GEMM2 epilogue resolves peer addresses in-kernel with
``cco.Window(handle).lsa_ptr(pe, 0)``. A HIP/HipKittens kernel cannot call cco, so this
one-block FlyDSL kernel writes ``lsa_ptr(pe, 0)`` for every peer into an int64 tensor that
such a kernel can index. The result is cached per (arena handle, world size); the probe
runs eagerly on first use and refuses to run under graph capture (it would then be
captured, and its result is needed on the host side of the capture anyway).
"""
from __future__ import annotations

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from flydsl.expr.typing import Int32, Int64

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from .config import _WAVE_SIZE as WAVE

_PROBES: dict[int, object] = {}
_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _make_probe(npes: int):
    block = ((npes + WAVE - 1) // WAVE) * WAVE

    @flyc.kernel(known_block_size=[block, 1, 1])
    def hk_arena_probe(arena: Int64, out_addr: Int64, n: Int32):
        tid = fx.thread_idx.x
        window = cco.Window(arena)
        if tid < n:
            base = fx.Int64(window.lsa_ptr(tid, 0))
            # plain system-scope global store, as combine.py does for its remote xdb slots
            comm_ops.store_i64_global_system(fx.Int64(out_addr) + fx.Int64(tid) * 8, base)

    @flyc.jit
    def run(arena: Int64, out_addr: Int64, n: Int32, stream=fx.Stream(None)):  # noqa: B008
        hk_arena_probe(arena, out_addr, n).launch(grid=(1, 1, 1), block=[block, 1, 1], stream=stream)

    return run


def arena_peer_bases(arena_handle: int, world_size: int, device: torch.device) -> torch.Tensor:
    """int64 [world_size] tensor: flat VA of each peer's arena window base (``lsa_ptr(pe, 0)``)."""
    key = (int(arena_handle), int(world_size))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "hk_arena_probe: first use happened under graph capture; run one eager forward first"
        )
    probe = _PROBES.get(world_size)
    if probe is None:
        probe = _make_probe(world_size)
        _PROBES[world_size] = probe
    out = torch.zeros(world_size, dtype=torch.int64, device=device)
    stream = torch.cuda.current_stream()
    _run_compiled(probe, int(arena_handle), out.data_ptr(), int(world_size), fx.Stream(stream))
    stream.synchronize()
    if int((out == 0).sum()) != 0:
        raise RuntimeError(f"hk_arena_probe: lsa_ptr returned 0 for some peer: {out.tolist()}")
    _CACHE[key] = out
    return out
