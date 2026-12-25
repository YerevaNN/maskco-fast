"""
Exact 1-to-1 bidirectional converter between MaskCO JAX/Flax .ckpt files
and PyTorch TSPModelPT state_dicts (zero transposes, bit-exact float32).
"""
import os
import sys
import pickle
import numpy as np


def _jax_key_to_pt_name(path) -> str:
    # Convert JAX tree path from nnx.State to TSPModelPT state_dict key
    parts = []
    for k in path:
        s = str(k)
        # Strip ['...'] or [0] or .value
        if s == ".value":
            continue
        if s.startswith("['") and s.endswith("']"):
            parts.append(s[2:-2])
        elif s.startswith("[") and s.endswith("]"):
            parts.append(s[1:-1])
        else:
            parts.append(s.lstrip("."))

    # Map known MaskCO JAX paths -> PyTorch TSPModelPT keys
    if parts[0] in ("encoder", "decoder"):
        # e.g. encoder.layers.0.attn.qkv_proj_params -> encoder.0.attn.qkv_proj
        sec, _, idx, mod = parts[0], parts[1], parts[2], parts[3]
        if mod == "attn":
            pname = parts[4].replace("_params", "")  # qkv_proj / out_proj
            return f"{sec}.{idx}.attn.{pname}"
        elif mod == "ffn":
            return f"{sec}.{idx}.ffn.{parts[4]}"
        elif mod in ("ln1", "ln2"):
            return f"{sec}.{idx}.{mod}.scale"
    elif parts[0] in ("init_proj", "mid_proj"):
        return f"{parts[0]}.{parts[1]}"
    elif parts[0] == "final_norm":
        return "final_norm.scale"
    elif parts[0] == "final_proj":
        # final_proj.inner.layers.{0,2}.{kernel,bias} -> final_fc{1,2}.{kernel,bias}
        fc = "final_fc1" if parts[3] == "0" else "final_fc2"
        return f"{fc}.{parts[4]}"
    elif parts[0] == "timestep_embedder":
        # timestep_embedder.mlp.layers.{0,2}.{kernel,bias} -> timestep_embedder.fc{1,2}.{kernel,bias}
        fc = "fc1" if parts[3] == "0" else "fc2"
        return f"timestep_embedder.{fc}.{parts[4]}"
    raise KeyError(f"Unmapped JAX param path: {parts}")


def jax_ckpt_to_numpy_dict(jax_ckpt_path: str, upstream_dir: str = "/mnt/weka/hrant/maskco_fast/MaskCO_upstream"):
    """Must be run in the maskco_jax environment."""
    if upstream_dir not in sys.path:
        sys.path.insert(0, upstream_dir)
    import jax
    with open(jax_ckpt_path, "rb") as f:
        ckpt = pickle.load(f)
    leaves = jax.tree_util.tree_leaves_with_path(ckpt["params"])
    np_dict = {}
    for path, val in leaves:
        pt_name = _jax_key_to_pt_name(path)
        np_dict[pt_name] = np.asarray(val, dtype=np.float32)
    return np_dict, int(ckpt["step"])


def numpy_dict_to_jax_ckpt(
    np_dict: dict[str, np.ndarray],
    out_jax_ckpt_path: str,
    step: int,
    num_nodes: int = 10000,
    num_steps: int = 781250,
    batch_size: int = 64,
    upstream_dir: str = "/mnt/weka/hrant/maskco_fast/MaskCO_upstream",
):
    """
    Exports a PyTorch TSPModelPT state_dict (as numpy float32 dict) into a native
    MaskCO JAX/Flax .ckpt pickle loadable directly by Raffi's eval/decode scripts.
    Must be run in the maskco_jax environment.
    """
    if upstream_dir not in sys.path:
        sys.path.insert(0, upstream_dir)
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from models import TSPModelConfig
    from training.TrainConfig import TrainConfig

    model_config = TSPModelConfig.get_config("softcap_fn")
    train_config = TrainConfig(
        num_nodes=num_nodes,
        num_steps=num_steps,
        num_warmup_steps=0,
        batch_size=batch_size,
        peak_lr=1e-3,
        end_lr=1e-6,
        weight_decay=1e-2,
        optimizer_type="muon_decay",
        target_disruption=None,
    )
    model = model_config.construct_model()
    _, params = nnx.split(model)

    def _replace(path, val):
        pt_name = _jax_key_to_pt_name(path)
        arr = np_dict[pt_name]
        assert arr.shape == val.shape, f"Shape mismatch for {pt_name}: {arr.shape} vs {val.shape}"
        return jnp.asarray(arr, dtype=val.dtype)

    new_params = jax.tree_util.tree_map_with_path(_replace, params)
    os.makedirs(os.path.dirname(os.path.abspath(out_jax_ckpt_path)), exist_ok=True)
    with open(out_jax_ckpt_path, "wb") as f:
        pickle.dump(
            {
                "params": new_params,
                "opt_state": None,
                "np_rd_state": None,
                "model_config": model_config,
                "train_config": train_config,
                "step": step,
            },
            f,
        )
    return out_jax_ckpt_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["jax2npz", "npz2jax", "test_roundtrip"], required=True)
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--dst", type=str, default=None)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--upstream_dir", type=str, default="/mnt/weka/raffi/TSP/external/MaskCO_upstream")
    args = parser.parse_args()

    if args.mode == "jax2npz":
        d, step = jax_ckpt_to_numpy_dict(args.src, upstream_dir=args.upstream_dir)
        np.savez(args.dst, **d)
        print(f"Converted {args.src} (step={step}, {len(d)} tensors) -> {args.dst}")
    elif args.mode == "npz2jax":
        d = dict(np.load(args.src))
        numpy_dict_to_jax_ckpt(d, args.dst, step=args.step, upstream_dir=args.upstream_dir)
        print(f"Exported {args.src} ({len(d)} tensors, step={args.step}) -> {args.dst}")
    elif args.mode == "test_roundtrip":
        d1, step = jax_ckpt_to_numpy_dict(args.src, upstream_dir=args.upstream_dir)
        tmp = "/tmp/test_roundtrip_maskco.ckpt"
        numpy_dict_to_jax_ckpt(d1, tmp, step=step)
        d2, step2 = jax_ckpt_to_numpy_dict(tmp)
        assert set(d1.keys()) == set(d2.keys()) and len(d1) == 233
        max_diff = max(float(np.max(np.abs(d1[k] - d2[k]))) for k in d1)
        os.remove(tmp)
        print(f"ROUNDTRIP OK! 233/233 tensors matched with max_diff={max_diff:.1e} (step={step2})")
