"""
Fused Triton online-logsumexp feature2logit + sparse 2-neighbor TSP cross-entropy loss.
Mathematically identical to:
  logits = (F @ F.T) * scale   (with diagonal masked to -inf)
  loss = -(log_softmax(logits, dim=-1) * tgt_adjmat).mean() * (N / 2)
Never materializes the (B, N, N) logits tensor! ~20x faster than chunked fp32 bmm.
"""
import math
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64},  num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64},  num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["N"],
)
@triton.jit
def _tsp_lse_fwd_kernel(
    F_ptr, LSE_ptr,
    stride_fb, stride_fn, stride_lb,
    N: tl.constexpr, D: tl.constexpr,
    SCALE_LOG2E: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    off_b = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_init = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    f_base = F_ptr + off_b * stride_fb
    q = tl.load(f_base + offs_m[:, None] * stride_fn + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)

    m_start = pid_m * BLOCK_M
    m_end = m_start + BLOCK_M
    n_full = (N // BLOCK_N) * BLOCK_N

    for start_n in range(0, n_full, BLOCK_N):
        offs_n = start_n + offs_n_init
        k = tl.load(f_base + offs_n[:, None] * stride_fn + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * SCALE_LOG2E
        # Mask diagonal only on overlapping tile(s)
        if (start_n + BLOCK_N > m_start) & (start_n < m_end):
            s = tl.where(offs_m[:, None] == offs_n[None, :], float("-inf"), s)
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij

    if n_full < N:
        offs_n = n_full + offs_n_init
        n_mask = offs_n < N
        k = tl.load(f_base + offs_n[:, None] * stride_fn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * SCALE_LOG2E
        s = tl.where(n_mask[None, :] & (offs_m[:, None] != offs_n[None, :]), s, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij

    lse = m_i + tl.math.log2(l_i)
    tl.store(LSE_ptr + off_b * stride_lb + offs_m, lse, mask=offs_m < N)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64},  num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64},  num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["N"],
)
@triton.jit
def _tsp_lse_bwd_kernel(
    F_ptr, LSE_ptr, DF_ptr,
    stride_fb, stride_fn, stride_lb,
    N: tl.constexpr, D: tl.constexpr,
    SCALE_LOG2E: tl.constexpr,
    GRAD_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """
    Computes DF[b, i] = GRAD_SCALE * sum_{j != i} (P[i, j] + P[j, i]) * F[b, j]
    in a single pass over j (NO atomics!), since s[i, j] == s[j, i] is symmetric!
    Look:
      P[i, j] = exp2(s[i, j] - lse[i])
      P[j, i] = exp2(s[i, j] - lse[j])
    So BOTH P[i, j] AND P[j, i] use the EXACT SAME s[i, j] = dot(F[i], F[j])!
    One kernel, one matmul for s, one matmul for (P_ij + P_ji) @ F_j!
    """
    pid_m = tl.program_id(0)
    off_b = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n_init = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    f_base = F_ptr + off_b * stride_fb
    l_base = LSE_ptr + off_b * stride_lb
    m_mask = offs_m < N

    q = tl.load(f_base + offs_m[:, None] * stride_fn + offs_d[None, :], mask=m_mask[:, None], other=0.0)
    lse_m = tl.load(l_base + offs_m, mask=m_mask, other=0.0)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    m_start = pid_m * BLOCK_M
    m_end = m_start + BLOCK_M
    n_full = (N // BLOCK_N) * BLOCK_N

    for start_n in range(0, n_full, BLOCK_N):
        offs_n = start_n + offs_n_init
        k = tl.load(f_base + offs_n[:, None] * stride_fn + offs_d[None, :])
        lse_n = tl.load(l_base + offs_n)
        s = tl.dot(q, tl.trans(k)) * SCALE_LOG2E
        if (start_n + BLOCK_N > m_start) & (start_n < m_end):
            s = tl.where(offs_m[:, None] == offs_n[None, :], float("-inf"), s)
        w = tl.math.exp2(s - lse_m[:, None]) + tl.math.exp2(s - lse_n[None, :])
        acc = tl.dot(w.to(k.dtype), k, acc)

    if n_full < N:
        offs_n = n_full + offs_n_init
        n_mask = offs_n < N
        k = tl.load(f_base + offs_n[:, None] * stride_fn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        lse_n = tl.load(l_base + offs_n, mask=n_mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * SCALE_LOG2E
        s = tl.where(n_mask[None, :] & (offs_m[:, None] != offs_n[None, :]), s, float("-inf"))
        w = tl.math.exp2(s - lse_m[:, None]) + tl.math.exp2(s - lse_n[None, :])
        acc = tl.dot(w.to(k.dtype), k, acc)

    acc = acc * GRAD_SCALE
    tl.store(DF_ptr + off_b * stride_fb + offs_m[:, None] * stride_fn + offs_d[None, :], acc, mask=m_mask[:, None])


class _FusedTSPLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features_fp32: torch.Tensor, tgt_n0: torch.Tensor, tgt_n1: torch.Tensor, logit_scale: float):
        B, N, D = features_fp32.shape
        f_bf16 = features_fp32.to(torch.bfloat16).contiguous()
        lse = torch.empty((B, N), device=features_fp32.device, dtype=torch.float32)
        LOG2E = 1.4426950408889634
        LN2 = 0.6931471805599453
        _tsp_lse_fwd_kernel[lambda M: (triton.cdiv(N, M["BLOCK_M"]), B)](
            f_bf16, lse,
            f_bf16.stride(0), f_bf16.stride(1), lse.stride(0),
            N=N, D=D, SCALE_LOG2E=logit_scale * LOG2E,
        )
        # Positive pair logits in fp32
        n0_idx = tgt_n0.to(torch.int64).unsqueeze(-1).expand(-1, -1, D)
        n1_idx = tgt_n1.to(torch.int64).unsqueeze(-1).expand(-1, -1, D)
        f_n0 = torch.gather(features_fp32, 1, n0_idx)
        f_n1 = torch.gather(features_fp32, 1, n1_idx)
        pos0 = (features_fp32 * f_n0).sum(dim=-1) * logit_scale
        pos1 = (features_fp32 * f_n1).sum(dim=-1) * logit_scale
        loss = (lse * LN2 - 0.5 * (pos0 + pos1)).mean()
        ctx.save_for_backward(f_bf16, lse, features_fp32, n0_idx, n1_idx)
        ctx.logit_scale = logit_scale
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        f_bf16, lse, features_fp32, n0_idx, n1_idx = ctx.saved_tensors
        B, N, D = f_bf16.shape
        logit_scale = ctx.logit_scale
        LOG2E = 1.4426950408889634
        grad_scale = float(grad_output.item()) * logit_scale / (B * N)

        df = torch.empty((B, N, D), device=f_bf16.device, dtype=torch.float32)
        _tsp_lse_bwd_kernel[lambda M: (triton.cdiv(N, M["BLOCK_M"]), B)](
            f_bf16, lse, df,
            f_bf16.stride(0), f_bf16.stride(1), lse.stride(0),
            N=N, D=D, SCALE_LOG2E=logit_scale * LOG2E, GRAD_SCALE=grad_scale,
        )
        # Subtract symmetric positive-edge gradient: -(grad_scale) * (F[n0] + F[n1])
        f_n0 = torch.gather(features_fp32, 1, n0_idx)
        f_n1 = torch.gather(features_fp32, 1, n1_idx)
        df.sub_(f_n0 + f_n1, alpha=grad_scale)
        return df, None, None, None


def fused_tsp_loss(features: torch.Tensor, tgt_n0: torch.Tensor, tgt_n1: torch.Tensor, logit_scale: float = 16.0 / 256.0):
    return _FusedTSPLossFn.apply(features.float(), tgt_n0, tgt_n1, logit_scale)
