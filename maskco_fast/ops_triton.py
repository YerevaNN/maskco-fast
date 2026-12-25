"""
Fused Triton kernels for NoBiasLayerNorm (bf16 in/out, fp32 stats/scale)
and SwiGLU gate (silu(xw) * xv) — eliminates fp32 full-tensor casts and
eager intermediate allocations across 22 Transformer layers.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _ln_fwd_kernel(
    X, W, Y, Mean, Rstd,
    stride_x, stride_y,
    N_ROWS, D: tl.constexpr, EPS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, D)
    x = tl.load(X + row * stride_x + cols).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / D
    rstd = tl.math.rsqrt(var + EPS)
    y = xc * rstd * w
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty))
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)


@triton.jit
def _ln_bwd_dx_kernel(
    X, W, DY, Mean, Rstd, DX, DW_partial,
    stride_x, stride_dy, stride_dx,
    N_ROWS, D: tl.constexpr, BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, D)
    rmask = rows < N_ROWS
    x = tl.load(X + rows[:, None] * stride_x + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    dy = tl.load(DY + rows[:, None] * stride_dy + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    w = tl.load(W + cols).to(tl.float32)
    mean = tl.load(Mean + rows, mask=rmask, other=0.0)
    rstd = tl.load(Rstd + rows, mask=rmask, other=0.0)

    xhat = (x - mean[:, None]) * rstd[:, None]
    wdy = w[None, :] * dy
    c1 = tl.sum(xhat * wdy, axis=1) / D
    c2 = tl.sum(wdy, axis=1) / D
    dx = (wdy - (xhat * c1[:, None] + c2[:, None])) * rstd[:, None]
    tl.store(DX + rows[:, None] * stride_dx + cols[None, :], dx.to(DX.dtype.element_ty), mask=rmask[:, None])

    dw = tl.sum(dy * xhat, axis=0)
    tl.store(DW_partial + pid * D + cols, dw)


class _FusedNoBiasLN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        M = x2d.shape[0]
        y2d = torch.empty_like(x2d)
        mean = torch.empty((M,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((M,), device=x.device, dtype=torch.float32)
        _ln_fwd_kernel[(M,)](x2d, weight, y2d, mean, rstd, x2d.stride(0), y2d.stride(0), M, D=D, EPS=eps, num_warps=4)
        ctx.save_for_backward(x2d, weight, mean, rstd)
        ctx.orig_shape = orig_shape
        return y2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, mean, rstd = ctx.saved_tensors
        D = x2d.shape[-1]
        M = x2d.shape[0]
        dy2d = dy.reshape(-1, D).contiguous()
        dx2d = torch.empty_like(x2d)
        BLOCK_R = 64
        n_blocks = triton.cdiv(M, BLOCK_R)
        dw_partial = torch.empty((n_blocks, D), device=x2d.device, dtype=torch.float32)
        _ln_bwd_dx_kernel[(n_blocks,)](
            x2d, weight, dy2d, mean, rstd, dx2d, dw_partial,
            x2d.stride(0), dy2d.stride(0), dx2d.stride(0),
            M, D=D, BLOCK_R=BLOCK_R, num_warps=4,
        )
        dw = dw_partial.sum(dim=0)
        return dx2d.view(ctx.orig_shape), dw, None


def fused_nobias_ln(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    return _FusedNoBiasLN.apply(x, weight, eps)


@triton.jit
def _swiglu_gate_fwd(XWV, OUT, N_ELEM, H: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEM
    row = offs // H
    col = offs % H
    base = row * (2 * H) + col
    a = tl.load(XWV + base, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(XWV + base + H, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    out = a * sig * b
    tl.store(OUT + offs, out.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_gate_bwd(XWV, DO, DXWV, N_ELEM, H: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEM
    row = offs // H
    col = offs % H
    base = row * (2 * H) + col
    a = tl.load(XWV + base, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(XWV + base + H, mask=mask, other=0.0).to(tl.float32)
    do = tl.load(DO + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    silu_a = a * sig
    da = do * b * (sig * (1.0 + a * (1.0 - sig)))
    db = do * silu_a
    tl.store(DXWV + base, da.to(DXWV.dtype.element_ty), mask=mask)
    tl.store(DXWV + base + H, db.to(DXWV.dtype.element_ty), mask=mask)


class _FusedSwiGLUGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xwv: torch.Tensor):
        # xwv: (..., 2*H) contiguous
        H = xwv.shape[-1] // 2
        out_shape = xwv.shape[:-1] + (H,)
        xwv_c = xwv.contiguous()
        out = torch.empty(out_shape, device=xwv.device, dtype=xwv.dtype)
        n_elem = out.numel()
        BLOCK = 1024
        _swiglu_gate_fwd[(triton.cdiv(n_elem, BLOCK),)](xwv_c, out, n_elem, H=H, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(xwv_c)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        (xwv_c,) = ctx.saved_tensors
        H = xwv_c.shape[-1] // 2
        do_c = do.contiguous()
        dxwv = torch.empty_like(xwv_c)
        n_elem = do_c.numel()
        BLOCK = 1024
        _swiglu_gate_bwd[(triton.cdiv(n_elem, BLOCK),)](xwv_c, do_c, dxwv, n_elem, H=H, BLOCK=BLOCK, num_warps=4)
        return dxwv


def fused_swiglu_gate(xwv: torch.Tensor):
    return _FusedSwiGLUGate.apply(xwv)
