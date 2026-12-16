"""Triton GPU DSL kernel for vocabulary-chunked online Fisher-Rao accumulation.

Kept in a dedicated module so Triton's AST compiler sees pure Triton DSL
signatures without Python type-checker wrapper globals.
"""
# pyright: basic
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917

import triton
import triton.language as tl


@triton.jit
def fisher_rao_tile_kernel(
    z_ptr,
    dz_ptr,
    m_ptr,
    l_ptr,
    mu_ptr,
    s_ptr,
    stride_zb,
    stride_zv,
    stride_dzb,
    stride_dzv,
    stride_dzk,
    stride_mub,
    stride_muk,
    stride_sb,
    stride_sk1,
    stride_sk2,
    v_len,
    k_dim,
    block_v: tl.constexpr,
    block_k: tl.constexpr,
):
    """Fused online softmax + first/second moment tile accumulation in FP32 SRAM."""
    pid_b = tl.program_id(0)
    offs_k = tl.arange(0, block_k)
    mask_k = offs_k < k_dim

    run_m = tl.load(m_ptr + pid_b).to(tl.float32)
    run_l = tl.load(l_ptr + pid_b).to(tl.float32)

    mu_ptrs = mu_ptr + pid_b * stride_mub + offs_k * stride_muk
    run_mu = tl.load(mu_ptrs, mask=mask_k, other=0.0).to(tl.float32)

    s_ptrs = s_ptr + pid_b * stride_sb + offs_k[:, None] * stride_sk1 + offs_k[None, :] * stride_sk2
    mask_kk = mask_k[:, None] & mask_k[None, :]
    run_s = tl.load(s_ptrs, mask=mask_kk, other=0.0).to(tl.float32)

    for v_start in range(0, v_len, block_v):
        offs_v = v_start + tl.arange(0, block_v)
        mask_v = offs_v < v_len

        z = tl.load(
            z_ptr + pid_b * stride_zb + offs_v * stride_zv,
            mask=mask_v,
            other=-float("inf"),
        ).to(tl.float32)
        tile_m = tl.max(z, axis=0)
        new_m = tl.maximum(run_m, tile_m)
        alpha = tl.where(run_m <= -float("inf"), 0.0, tl.exp(run_m - new_m))
        weights = tl.where(mask_v, tl.exp(z - new_m), 0.0)

        dz_ptrs = (
            dz_ptr
            + pid_b * stride_dzb
            + offs_v[:, None] * stride_dzv
            + offs_k[None, :] * stride_dzk
        )
        dz = tl.load(dz_ptrs, mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        weighted_dz = weights[:, None] * dz

        run_l = run_l * alpha + tl.sum(weights, axis=0)
        run_mu = run_mu * alpha + tl.sum(weighted_dz, axis=0)
        run_s = run_s * alpha + tl.dot(tl.trans(weighted_dz), dz, input_precision="ieee")
        run_m = new_m

    tl.store(m_ptr + pid_b, run_m)
    tl.store(l_ptr + pid_b, run_l)
    tl.store(mu_ptrs, run_mu, mask=mask_k)
    tl.store(s_ptrs, run_s, mask=mask_kk)
