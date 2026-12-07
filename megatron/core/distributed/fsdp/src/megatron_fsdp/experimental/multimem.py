# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NVLS ``multimem.ld_reduce`` reduce-scatter kernels for symmetric-memory DBuffers.

Triton is optional: without it, ``supports`` is False and callers keep their PyTorch path.
"""

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

# Each ld_reduce reads one 16-byte vector at the same multicast address on every peer.
_VECTOR_BYTES = 16
_BLOCK = 1024

if HAVE_TRITON:

    @triton.jit
    def _ld_reduce_bf16x8(addr):
        """Sum 8 bf16 at ``addr`` over every peer, accumulating in fp32."""
        return tl.inline_asm_elementwise(
            asm="multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
            "{$0, $1, $2, $3}, [$4];",
            constraints="=r,=r,=r,=r,l",
            args=[addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _ld_reduce_f32x4(addr):
        """Sum 4 fp32 at ``addr`` over every peer."""
        return tl.inline_asm_elementwise(
            asm="multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0, $1, $2, $3}, [$4];",
            constraints="=r,=r,=r,=r,l",
            args=[addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _multimem_reduce_kernel(mc_base, out_ptr, nvec, BLOCK: tl.constexpr, IS_BF16: tl.constexpr):
        """Write the peer sum of vector ``v`` at ``mc_base`` to ``out_ptr`` (int32 words) ``4v``."""
        vec = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = vec < nvec
        # The asm cannot be masked, so tail lanes reload the last valid vector.
        safe = tl.where(mask, vec, nvec - 1)
        addr = mc_base.to(tl.uint64) + safe.to(tl.uint64) * 16
        if IS_BF16:
            a, b, c, d = _ld_reduce_bf16x8(addr)
        else:
            a, b, c, d = _ld_reduce_f32x4(addr)
        out = out_ptr + vec * 4
        tl.store(out + 0, a.to(tl.int32, bitcast=True), mask=mask)
        tl.store(out + 1, b.to(tl.int32, bitcast=True), mask=mask)
        tl.store(out + 2, c.to(tl.int32, bitcast=True), mask=mask)
        tl.store(out + 3, d.to(tl.int32, bitcast=True), mask=mask)


def supports(handle, dtype: torch.dtype) -> bool:
    """Whether ``reduce_aligned`` can sum ``dtype`` over ``handle``'s group."""
    return (
        HAVE_TRITON
        and dtype in (torch.bfloat16, torch.float32)
        and handle.world_size > 1
        and bool(getattr(handle, "multicast_ptr", 0))
    )


def reduce_aligned(handle, src: torch.Tensor, out: torch.Tensor, start: int) -> tuple[int, int]:
    """Sum ``src[start:start + out.numel()]`` over every peer into ``out``, 16 bytes at a time.

    Covers the 16-byte-aligned middle of the range and returns it as ``(lo, hi)``, element
    indices into ``out``; the caller sums the unaligned head ``[0, lo)`` and tail ``[hi, n)``.
    NVSwitch picks the summation order, so results repeat bit for bit but may differ from a
    rank-order sum by rounding. Callers barrier before (partials written) and after.
    """
    elem = src.element_size()
    per_vec = _VECTOR_BYTES // elem
    # multicast_ptr points at src's storage; add src's view offset and start, as in
    # comm_utils._multicast_to_peers.
    view_offset = src.data_ptr() - src.untyped_storage().data_ptr()
    address = handle.multicast_ptr + view_offset + start * elem
    n = out.numel()
    lo = min(n, (-address % _VECTOR_BYTES) // elem)
    nvec = (n - lo) // per_vec
    hi = lo + nvec * per_vec
    # The int32 view of the output needs 4-byte alignment.
    if not nvec or (out.data_ptr() + lo * elem) % 4:
        return 0, 0
    _multimem_reduce_kernel[(triton.cdiv(nvec, _BLOCK),)](
        address + lo * elem,
        out.narrow(0, lo, hi - lo).view(torch.int32),
        nvec,
        BLOCK=_BLOCK,
        IS_BF16=src.dtype == torch.bfloat16,
        num_warps=8,
    )
    return lo, hi
