"""
Gold-standard step-by-step equivalence proof on REAL TSP-10,000 instances from Raffi's dataset
between:
  (A) Raffi's unmodified JAX MaskCO (TSPModel softcap_fn + muon_decay)
  (B) Our final optimized PyTorch + Hopper Triton MaskCO (TSPModelPT + attn_hopper +
      loss_triton + ops_triton + batched MaskCOMuonDecay + tour-order banded bias)
"""
import os
import sys
import argparse
import numpy as np


def load_real_batches(npz_path: str, num_steps: int, B: int, N: int, seed: int = 12345):
    sys.path.insert(0, "/mnt/weka/hrant/maskco_fast")
    from maskco_fast.data_pt import open_npz_memmap
    coords_mm, tours_mm = open_npz_memmap(npz_path)
    rng = np.random.default_rng(seed)
    batches = []
    for s in range(num_steps):
        idx = np.arange(s * B, (s + 1) * B)
        coords = np.array(coords_mm[idx, :N], dtype=np.float32, copy=True)
        tours = np.array(tours_mm[idx, :N], dtype=np.int32, copy=True)
        timestep = rng.uniform(0.05, 0.95, size=(B,)).astype(np.float32)
        mask = (rng.uniform(0.0, 1.0, size=(B, N)) < timestep[:, None])
        batches.append((coords, tours, timestep, mask))
    return batches


def run_jax(args):
    sys.path.insert(0, "/mnt/weka/hrant/maskco_fast/MaskCO_upstream")
    sys.path.insert(0, "/mnt/weka/hrant/maskco_fast")
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from models import TSPModelConfig
    from training.TrainConfig import TrainConfig
    from modules.functional import coord_normalize
    from helpers import sol2adj, sol2adj_with_mask
    from maskco_fast.ckpt_convert import _jax_key_to_pt_name

    init_np = dict(np.load(args.init_npz))
    model_config = TSPModelConfig.get_config("softcap_fn")
    train_config = TrainConfig(
        num_nodes=args.num_nodes, num_steps=781250, num_warmup_steps=0,
        batch_size=args.batch_size, peak_lr=1e-3, end_lr=1e-6,
        weight_decay=1e-2, optimizer_type="muon_decay", target_disruption=None,
    )
    model = model_config.construct_model()
    graphdef, params = nnx.split(model)
    params = jax.tree_util.tree_map_with_path(
        lambda p, v: jnp.asarray(init_np[_jax_key_to_pt_name(p)], dtype=v.dtype), params
    )
    tx = train_config.init_optimizer()
    opt_state = tx.init(params)

    @jax.jit
    def step_fn(params, opt_state, coords, target, timestep, mask):
        raw_features = coord_normalize(coords)
        tgt_adjmat = sol2adj(target, dtype=jnp.float32)
        cur_adjmat = sol2adj_with_mask(target, mask=mask, dtype=jnp.float16)
        def loss_fn(p):
            m = nnx.merge(graphdef, p)
            feats = m.encode(raw_features)
            logits = m.decode(feats, timestep, cur_adjmat)
            logits = jax.nn.log_softmax(logits)
            return -(logits * tgt_adjmat).mean() * (args.num_nodes / 2)
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return loss, grads, new_params, new_opt_state

    batches = load_real_batches(args.data, args.steps, args.batch_size, args.num_nodes)
    losses = []
    step1_grads = {}
    for s, (c, t, ts, m) in enumerate(batches):
        loss, grads, params, opt_state = step_fn(
            params, opt_state, jnp.asarray(c), jnp.asarray(t), jnp.asarray(ts), jnp.asarray(m)
        )
        losses.append(float(loss))
        if s == 0:
            for p, g in jax.tree_util.tree_leaves_with_path(grads):
                step1_grads[_jax_key_to_pt_name(p)] = np.asarray(g, dtype=np.float32)
        print(f"[JAX N={args.num_nodes}] step {s+1:2d} loss={losses[-1]:.6f}", flush=True)

    final_params = {
        _jax_key_to_pt_name(p): np.asarray(v, dtype=np.float32)
        for p, v in jax.tree_util.tree_leaves_with_path(params)
    }
    np.savez(args.ref_out, losses=np.array(losses, dtype=np.float64),
             **{f"g1__{k}": v for k, v in step1_grads.items()},
             **{f"fp__{k}": v for k, v in final_params.items()})
    print(f"[JAX] Saved reference to {args.ref_out}")


def run_pt(args):
    sys.path.insert(0, "/mnt/weka/hrant/maskco_fast")
    import torch
    from maskco_fast.maskco_pt import TSPModelPT
    from maskco_fast.muon_pt import MaskCOMuonDecay

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    ref = dict(np.load(args.ref_out))
    ref_losses = ref["losses"]

    init_np = dict(np.load(args.init_npz))
    model = TSPModelPT().to(device)
    model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in init_np.items()}, strict=True)
    opt = MaskCOMuonDecay(
        model.parameters(), peak_lr=1e-3, init_lr=1e-6, end_lr=1e-6,
        warmup_steps=0, decay_steps=781250, weight_decay=1e-2,
    )

    batches = load_real_batches(args.data, args.steps, args.batch_size, args.num_nodes)
    pt_losses = []
    cos_sims = []
    rel_diffs = []

    for s, (c, t, ts, m) in enumerate(batches):
        coords = torch.from_numpy(c).to(device)
        target = torch.from_numpy(t).to(device)
        timestep = torch.from_numpy(ts).to(device)
        edge_mask = torch.from_numpy(m).to(device).to(torch.uint8)

        # Reorder coords into tour order (exact permutation invariance!)
        idx = target.long().unsqueeze(-1).expand(-1, -1, 2)
        coords_tour = torch.gather(coords, 1, idx)

        opt.zero_grad()
        loss = model(coords_tour, timestep, edge_mask)
        loss.backward()
        pt_losses.append(float(loss.item()))

        if s == 0:
            for name, p in model.named_parameters():
                g_pt = p.grad.detach().cpu().numpy().astype(np.float64).ravel()
                g_jx = ref[f"g1__{name}"].astype(np.float64).ravel()
                n_pt, n_jx = np.linalg.norm(g_pt), np.linalg.norm(g_jx)
                cos = float(np.dot(g_pt, g_jx) / (n_pt * n_jx + 1e-12))
                rel = float(np.linalg.norm(g_pt - g_jx) / (n_jx + 1e-12))
                cos_sims.append((cos, name, n_jx))
                rel_diffs.append((rel, name, n_jx))
        opt.step()
        print(f"[PT-Fast N={args.num_nodes}] step {s+1:2d} loss={pt_losses[-1]:.6f}  ref={ref_losses[s]:.6f}  diff={abs(pt_losses[-1]-ref_losses[s]):.2e}", flush=True)

    param_rel_diffs = []
    for name, p in model.named_parameters():
        p_pt = p.detach().cpu().numpy().astype(np.float64).ravel()
        p_jx = ref[f"fp__{name}"].astype(np.float64).ravel()
        rel = float(np.linalg.norm(p_pt - p_jx) / (np.linalg.norm(p_jx) + 1e-12))
        param_rel_diffs.append((rel, name))

    min_cos, min_cos_name, min_cos_norm = min(cos_sims)
    med_cos = float(np.median([x[0] for x in cos_sims]))
    mean_cos = float(np.mean([x[0] for x in cos_sims]))
    # Global flattened gradient cosine similarity across all 18M params
    g_all_pt = np.concatenate([p.grad.detach().cpu().numpy().astype(np.float64).ravel() for _, p in model.named_parameters()])
    max_prel, max_prel_name = max(param_rel_diffs)
    med_prel = float(np.median([x[0] for x in param_rel_diffs]))
    max_ldiff = float(np.max(np.abs(np.array(pt_losses) - ref_losses)))
    mean_ldiff = float(np.mean(np.abs(np.array(pt_losses) - ref_losses)))
    print("\n================ REAL TSP-10K EQUIVALENCE SUMMARY ================")
    print(f"Data: {args.data}, steps={args.steps}, B={args.batch_size}, N={args.num_nodes}")
    print(f"Loss abs diff (mean / max)             : {mean_ldiff:.6e} / {max_ldiff:.6e}")
    print(f"Step-1 grad cosine sim (min/med/mean)  : {min_cos:.6f} ({min_cos_name}, ||g||={min_cos_norm:.2e}) / {med_cos:.6f} / {mean_cos:.6f}")
    print(f"Final param rel L2 diff (med / max)    : {med_prel:.6e} / {max_prel:.6e} ({max_prel_name})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["jax", "pt"], required=True)
    parser.add_argument("--data", type=str, default="/mnt/weka/raffi/TSP/external/datasets/tsp10000_c3_ft125k_fast_nn3.npz")
    parser.add_argument("--init_npz", type=str, default="/mnt/weka/hrant/maskco_fast/ref_init.npz")
    parser.add_argument("--ref_out", type=str, default="/mnt/weka/hrant/maskco_fast/jax_ref_real10k.npz")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_nodes", type=int, default=10000)
    args = parser.parse_args()
    if args.phase == "jax":
        run_jax(args)
    else:
        run_pt(args)
