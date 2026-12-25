import os
import sys
import time
import glob
import math
import argparse
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from maskco_fast.maskco_pt import TSPModelPT
from maskco_fast.muon_pt import MaskCOMuonDecay
from maskco_fast.data_pt import FastTSPDataset, augment_coords_gpu


def find_latest_ckpt(savedir: str):
    if not savedir or not os.path.isdir(savedir):
        return None, 0
    files = glob.glob(os.path.join(savedir, "step*.pt"))
    best_step = 0
    best_path = None
    for p in files:
        base = os.path.basename(p)
        try:
            s = int(base[4:-3])
            if s > best_step:
                best_step = s
                best_path = p
        except ValueError:
            pass
    return best_path, best_step


def save_pt_ckpt(path: str, model: TSPModelPT, opt: MaskCOMuonDecay, step: int, args):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "opt_step_count": opt.step_count,
            "muon_buf": {k: v.cpu() for k, v in opt.muon_buf.items()},
            "adam_mu": {k: v.cpu() for k, v in opt.adam_mu.items()},
            "adam_nu": {k: v.cpu() for k, v in opt.adam_nu.items()},
            "args": vars(args),
        },
        tmp,
    )
    os.replace(tmp, path)


def load_pt_ckpt(path: str, model: TSPModelPT, opt: MaskCOMuonDecay, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    opt.step_count = ckpt["opt_step_count"]
    for k, v in ckpt["muon_buf"].items():
        opt.muon_buf[k].copy_(v.to(device))
    for k, v in ckpt["adam_mu"].items():
        opt.adam_mu[k].copy_(v.to(device))
    for k, v in ckpt["adam_nu"].items():
        opt.adam_nu[k].copy_(v.to(device))
    return int(ckpt["step"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--savedir", type=str, required=True)
    parser.add_argument("--num_nodes", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_steps", type=int, default=781250)
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--peak_lr", type=float, default=1e-3)
    parser.add_argument("--end_lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--save_interval", type=int, default=5000)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--init_npz", type=str, default=None)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    assert args.batch_size % world_size == 0
    bs_per_gpu = args.batch_size // world_size

    torch.manual_seed(args.seed)
    np.random.seed(args.seed + rank)

    t0 = time.perf_counter()
    ds = FastTSPDataset(args.data)
    if rank == 0:
        print(f"[fast] Opened dataset {args.data} ({len(ds)} instances, N={ds.num_nodes}) via mmap in {(time.perf_counter()-t0)*1000:.1f} ms", flush=True)

    raw_model = TSPModelPT().to(device)
    if args.init_npz is not None:
        d = dict(np.load(args.init_npz))
        raw_model.load_state_dict({k: torch.from_numpy(v).to(device) for k, v in d.items()}, strict=True)
        if rank == 0:
            print(f"[fast] Loaded initial weights from {args.init_npz}", flush=True)

    opt = MaskCOMuonDecay(
        raw_model.parameters(),
        peak_lr=args.peak_lr,
        init_lr=1e-6,
        end_lr=args.end_lr,
        warmup_steps=args.num_warmup_steps,
        decay_steps=args.num_steps,
        weight_decay=args.weight_decay,
    )

    step = 0
    resume_path = args.ckpt
    if resume_path is None:
        resume_path, _ = find_latest_ckpt(args.savedir)
    if resume_path is not None and os.path.exists(resume_path):
        step = load_pt_ckpt(resume_path, raw_model, opt, device)
        if rank == 0:
            print(f"[fast] Resumed from {resume_path} at step {step}", flush=True)

    if step >= args.num_steps:
        if rank == 0:
            print(f"[fast] Already reached step {step} >= {args.num_steps}, exiting.", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return

    model = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False) if world_size > 1 else raw_model

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 1000 * rank + step)

    epoch = 0
    t_log = time.perf_counter()
    steps_since_log = 0

    while step < args.num_steps:
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed + epoch, drop_last=True) if world_size > 1 else None
        loader = DataLoader(
            ds,
            batch_size=bs_per_gpu,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )
        for coords_cpu, target_cpu in loader:
            step += 1
            coords = coords_cpu.to(device, non_blocking=True)
            target = target_cpu.to(device, non_blocking=True)
            # Reorder nodes into tour order (100% invariant for positional-encoding-free TSPModel!)
            idx = target.long().unsqueeze(-1).expand(-1, -1, 2)
            coords = torch.gather(coords, 1, idx)
            coords = augment_coords_gpu(coords, generator=gen)

            timestep = torch.rand(bs_per_gpu, device=device, dtype=torch.float32, generator=gen)
            edge_mask = (torch.rand(bs_per_gpu, args.num_nodes, device=device, generator=gen) < timestep[:, None]).to(torch.uint8)

            opt.zero_grad()
            loss = model(coords, timestep, edge_mask)
            loss.backward()
            lr = opt.step()
            steps_since_log += 1

            if step == 1 or step % args.log_interval == 0:
                loss_val = loss.detach()
                if world_size > 1:
                    dist.all_reduce(loss_val, op=dist.ReduceOp.AVG)
                if rank == 0:
                    now = time.perf_counter()
                    dt = (now - t_log) / max(1, steps_since_log)
                    days = (args.num_steps * dt) / 86400.0
                    print(f"[fast] step {step} loss={loss_val.item():.4f} lr={lr:.3e} s/step={dt:.3f} est_days={days:.2f} t={time.time():.1f}", flush=True)
                    t_log = now
                    steps_since_log = 0

            if step % args.save_interval == 0 and rank == 0:
                save_pt_ckpt(os.path.join(args.savedir, f"step{step}.pt"), raw_model, opt, step, args)

            if step >= args.num_steps:
                if step % args.save_interval != 0 and rank == 0:
                    save_pt_ckpt(os.path.join(args.savedir, f"step{step}.pt"), raw_model, opt, step, args)
                if rank == 0:
                    print(f"[fast] Reached num_steps={args.num_steps}, stopping.", flush=True)
                break
        epoch += 1

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
