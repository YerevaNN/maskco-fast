import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attn_hopper import hopper_tour_attn
from .loss_triton import fused_tsp_loss
from .ops_triton import fused_nobias_ln, fused_swiglu_gate


def coord_normalize(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=-2, keepdim=True)
    norms = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    return x / norms.mean(dim=-2, keepdim=True)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf * rms * self.scale


def _ln_swiglu_res(x, ln_scale, w, v, w2, w_bias, v_bias, w2_bias):
    h = fused_nobias_ln(x, ln_scale, 1e-6)
    dt = h.dtype
    wv = torch.cat([w, v], dim=-1).to(dt)
    bv = torch.cat([w_bias, v_bias], dim=-1).to(dt)
    xwv = torch.matmul(h, wv) + bv
    g = fused_swiglu_gate(xwv)
    return x + torch.matmul(g, w2.to(dt)) + w2_bias.to(dt)


def _ln_qkv(x, ln_scale, qkv_proj, num_heads: int, head_dim: int):
    B, S, _ = x.shape
    h = fused_nobias_ln(x, ln_scale, 1e-6)
    qkv = torch.matmul(h, qkv_proj.to(h.dtype))
    qkv = qkv.view(B, S, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4).contiguous()
    return qkv[0], qkv[1], qkv[2]


def _out_res(x, out, out_proj):
    B, H, S, D = out.shape
    o = out.transpose(1, 2).reshape(B, S, H * D)
    return x + torch.matmul(o, out_proj.to(o.dtype))


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.empty(embed_dim, hidden_dim))
        self.v = nn.Parameter(torch.empty(embed_dim, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(hidden_dim, embed_dim))
        self.w_bias = nn.Parameter(torch.empty(hidden_dim))
        self.v_bias = nn.Parameter(torch.empty(hidden_dim))
        self.w2_bias = nn.Parameter(torch.empty(embed_dim))
        nn.init.xavier_uniform_(self.w)
        nn.init.xavier_uniform_(self.v)
        nn.init.xavier_uniform_(self.w2)
        nn.init.normal_(self.w_bias, std=1e-6)
        nn.init.normal_(self.v_bias, std=1e-6)
        nn.init.normal_(self.w2_bias, std=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xw = torch.matmul(x, self.w.to(dt)) + self.w_bias.to(dt)
        xv = torch.matmul(x, self.v.to(dt)) + self.v_bias.to(dt)
        h = F.silu(xw) * xv
        return torch.matmul(h, self.w2.to(dt)) + self.w2_bias.to(dt)


class JAXLinear(nn.Module):
    """Linear storing kernel as (in_features, out_features) to match Flax nnx.Linear 1:1."""
    def __init__(self, in_features: int, out_features: int, bias: bool = True, compute_dtype=None):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.kernel = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.kernel)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            nn.init.normal_(self.bias, std=1e-6)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = self.compute_dtype if self.compute_dtype is not None else x.dtype
        y = torch.matmul(x.to(dt), self.kernel.to(dt))
        if self.bias is not None:
            y = y + self.bias.to(dt)
        return y


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, softcap: float = 30.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.softcap = softcap
        self.qkv_proj = nn.Parameter(torch.empty(embed_dim, 3 * embed_dim))
        self.out_proj = nn.Parameter(torch.empty(embed_dim, embed_dim))
        nn.init.xavier_uniform_(self.qkv_proj)
        nn.init.xavier_uniform_(self.out_proj)

    def forward(self, x: torch.Tensor, edge_mask=None) -> torch.Tensor:
        B, S, E = x.shape
        dt = x.dtype
        qkv = torch.matmul(x, self.qkv_proj.to(dt))
        qkv = qkv.view(B, S, 3, self.num_heads, self.head_dim)
        # Zero-copy views in (B, S, H, D) directly into Hopper Triton kernel!
        q = qkv[:, :, 0]
        k = qkv[:, :, 1]
        v = qkv[:, :, 2]
        out = hopper_tour_attn(q, k, v, edge_mask, self.softcap)
        out = out.view(B, S, E)
        return torch.matmul(out, self.out_proj.to(dt))


class NoBiasLayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), (x.shape[-1],), self.scale, None, self.eps).to(x.dtype)


class TransformerLayer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int, softcap: float = 30.0):
        super().__init__()
        self.ln1 = NoBiasLayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, softcap=softcap)
        self.ln2 = NoBiasLayerNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, hidden_dim)

    def forward(self, x: torch.Tensor, edge_mask=None) -> torch.Tensor:
        x = x.to(torch.bfloat16)
        q, k, v = _ln_qkv(x, self.ln1.scale, self.attn.qkv_proj, self.attn.num_heads, self.attn.head_dim)
        out = hopper_tour_attn(q, k, v, edge_mask, self.attn.softcap)
        x = _out_res(x, out, self.attn.out_proj)
        x = _ln_swiglu_res(
            x, self.ln2.scale,
            self.ffn.w, self.ffn.v, self.ffn.w2,
            self.ffn.w_bias, self.ffn.v_bias, self.ffn.w2_bias,
        )
        return x


class TimestepEmbedder(nn.Module):
    def __init__(self, embed_dim: int = 256, freq_dim: int = 256, scale: float = 1000.0):
        super().__init__()
        self.freq_dim = freq_dim
        self.scale = scale
        self.fc1 = JAXLinear(freq_dim, embed_dim, bias=True, compute_dtype=torch.bfloat16)
        self.fc2 = JAXLinear(embed_dim, embed_dim, bias=True, compute_dtype=torch.bfloat16)
        half = freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep.float() * self.scale
        args = t[:, None] * self.freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.fc2(F.silu(self.fc1(emb)))


class TSPModelPT(nn.Module):
    """
    Exact PyTorch equivalent of MaskCO TSPModel(--model_config softcap_fn).
    Expects coords ALREADY reordered in target tour order (0 -> 1 -> ... -> N-1 -> 0),
    which is 100% mathematically invariant (zero positional encodings in TSPModel).
    """
    def __init__(
        self,
        enc_layers: int = 16,
        dec_layers: int = 6,
        embed_dim: int = 256,
        num_heads: int = 8,
        softcap: float = 30.0,
    ):
        super().__init__()
        hidden_dim = embed_dim * 3
        self.init_proj = JAXLinear(2, embed_dim, bias=True, compute_dtype=torch.float32)
        self.encoder = nn.ModuleList([
            TransformerLayer(embed_dim, num_heads, hidden_dim, softcap=softcap)
            for _ in range(enc_layers)
        ])
        self.mid_proj = JAXLinear(embed_dim, embed_dim, bias=True, compute_dtype=torch.float32)
        self.timestep_embedder = TimestepEmbedder(embed_dim, 256, 1000.0)
        self.decoder = nn.ModuleList([
            TransformerLayer(embed_dim, num_heads, hidden_dim, softcap=softcap)
            for _ in range(dec_layers)
        ])
        self.final_fc1 = JAXLinear(embed_dim, embed_dim, bias=True, compute_dtype=torch.bfloat16)
        self.final_fc2 = JAXLinear(embed_dim, embed_dim, bias=True, compute_dtype=torch.bfloat16)
        self.final_norm = RMSNorm(embed_dim, eps=1e-6)
        self.final_logit_scale = 16.0 / 256.0
        self._cached_n = None
        self._cached_n0 = None
        self._cached_n1 = None

    def _get_tour_nbrs(self, B: int, N: int, device):
        if self._cached_n != (B, N, device):
            arange = torch.arange(N, device=device, dtype=torch.int32)
            self._cached_n0 = ((arange - 1) % N).unsqueeze(0).expand(B, -1).contiguous()
            self._cached_n1 = ((arange + 1) % N).unsqueeze(0).expand(B, -1).contiguous()
            self._cached_n = (B, N, device)
        return self._cached_n0, self._cached_n1

    def forward(self, coords_tour_order: torch.Tensor, timestep: torch.Tensor,
                edge_mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = coords_tour_order.shape
        x = self.init_proj(coord_normalize(coords_tour_order))
        for layer in self.encoder:
            x = layer(x)
        x = self.mid_proj(x)
        t_emb = self.timestep_embedder(timestep).to(x.dtype)
        x = x + t_emb[:, None, :]
        for layer in self.decoder:
            x = layer(x, edge_mask=edge_mask)
        x = self.final_fc2(F.silu(self.final_fc1(x)))
        x = self.final_norm(x)
        n0, n1 = self._get_tour_nbrs(B, N, x.device)
        return fused_tsp_loss(x, n0, n1, logit_scale=self.final_logit_scale)
