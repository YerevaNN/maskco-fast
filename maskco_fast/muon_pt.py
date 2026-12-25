import math
from collections import defaultdict
import torch


def zeropower_via_newtonschulz5_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Batched exact equivalent of zeropower_via_newtonschulz5.
    G: (K, M, N) float32 -> returns (K, M, N) float32.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16)
    norms = X.flatten(1).norm(dim=1).view(-1, 1, 1)
    X = X / (norms + eps)
    trans = X.shape[1] > X.shape[2]
    if trans:
        X = X.transpose(1, 2).contiguous()
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if trans:
        X = X.transpose(1, 2).contiguous()
    return X.to(G.dtype)


class MaskCOMuonDecay:
    """
    Batched exact PyTorch match to MaskCO's training/optimizers/muon.py (optimizer_type='muon_decay'):
      - Groups 2D params by shape for batched bmm Newton-Schulz (~40x faster than Python loop!)
      - Uses torch._foreach_* for 1D AdamW params
    """
    def __init__(
        self,
        params,
        peak_lr: float = 1e-3,
        init_lr: float = 1e-6,
        end_lr: float = 1e-6,
        warmup_steps: int = 0,
        decay_steps: int = 781250,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 1e-2,
        adamw_b1: float = 0.95,
        adamw_b2: float = 0.95,
        adamw_eps: float = 1e-8,
        nesterov: bool = True,
        adjust_lr: bool = True,
    ):
        self.params = list(params)
        self.peak_lr = peak_lr
        self.init_lr = init_lr
        self.end_lr = end_lr
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.momentum = momentum
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.adamw_b1 = adamw_b1
        self.adamw_b2 = adamw_b2
        self.adamw_eps = adamw_eps
        self.nesterov = nesterov
        self.adjust_lr = adjust_lr

        self.step_count = 0
        self.muon_buf = {}
        self.adam_mu = {}
        self.adam_nu = {}
        self.muon_groups = defaultdict(list)
        self.adam_indices = []
        for i, p in enumerate(self.params):
            if p.ndim == 2:
                self.muon_buf[i] = torch.zeros_like(p, dtype=torch.float32)
                self.muon_groups[tuple(p.shape)].append(i)
            else:
                self.adam_mu[i] = torch.zeros_like(p, dtype=torch.float32)
                self.adam_nu[i] = torch.zeros_like(p, dtype=torch.float32)
                self.adam_indices.append(i)

    def get_lr(self, count: int) -> float:
        if self.warmup_steps > 0 and count < self.warmup_steps:
            return self.init_lr + (self.peak_lr - self.init_lr) * (count / self.warmup_steps)
        decay_count = min(count - self.warmup_steps, max(1, self.decay_steps - self.warmup_steps))
        total_decay = max(1, self.decay_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_count / total_decay))
        return self.end_lr + (self.peak_lr - self.end_lr) * cosine

    @torch.no_grad()
    def step(self):
        lr = self.get_lr(self.step_count)
        self.step_count += 1
        b1, b2 = self.adamw_b1, self.adamw_b2
        bc1_next = 1.0 - (b1 ** (self.step_count + 1)) if self.nesterov else (1.0 - (b1 ** self.step_count))
        bc2 = 1.0 - (b2 ** self.step_count)

        # 1. Batched Muon for 2D params grouped by shape
        for shape, idxs in self.muon_groups.items():
            active = [i for i in idxs if self.params[i].grad is not None]
            if not active:
                continue
            G = torch.stack([self.params[i].grad.float() for i in active], dim=0)
            B = torch.stack([self.muon_buf[i] for i in active], dim=0)
            B.mul_(self.momentum).add_(G)
            U = G + self.momentum * B if self.nesterov else B
            U = zeropower_via_newtonschulz5_batched(U, steps=self.ns_steps)
            if self.adjust_lr:
                U.mul_(0.2 * math.sqrt(max(shape[0], shape[1])))
            P = torch.stack([self.params[i].data.float() for i in active], dim=0)
            if self.weight_decay != 0.0:
                U.add_(P, alpha=self.weight_decay)
            P.add_(U, alpha=-lr)
            for k, i in enumerate(active):
                self.muon_buf[i].copy_(B[k])
                self.params[i].data.copy_(P[k])

        # 2. Vectorized foreach AdamW for 1D params
        active_1d = [i for i in self.adam_indices if self.params[i].grad is not None]
        if active_1d:
            ps = [self.params[i].data for i in active_1d]
            gs = [self.params[i].grad.float() for i in active_1d]
            mus = [self.adam_mu[i] for i in active_1d]
            nus = [self.adam_nu[i] for i in active_1d]
            torch._foreach_mul_(mus, b1)
            torch._foreach_add_(mus, gs, alpha=1.0 - b1)
            torch._foreach_mul_(nus, b2)
            torch._foreach_addcmul_(nus, gs, gs, value=1.0 - b2)
            if self.nesterov:
                mu_hats = torch._foreach_mul(mus, b1 / bc1_next)
                torch._foreach_add_(mu_hats, gs, alpha=(1.0 - b1) / bc1_next)
            else:
                mu_hats = torch._foreach_div(mus, bc1_next)
            denoms = torch._foreach_sqrt(torch._foreach_div(nus, bc2))
            torch._foreach_add_(denoms, self.adamw_eps)
            updates = torch._foreach_div(mu_hats, denoms)
            if self.weight_decay != 0.0:
                torch._foreach_add_(updates, ps, alpha=self.weight_decay)
            torch._foreach_add_(ps, updates, alpha=-lr)

        return lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None
