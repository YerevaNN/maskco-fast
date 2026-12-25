import struct
import zipfile
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def open_npz_memmap(path: str):
    """
    Zero-copy memmap into an uncompressed (.npz ZIP_STORED) archive.
    Falls back to np.load if compressed.
    Returns (coords_array, opt_tours_array).
    """
    arrays = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in ("coords.npy", "opt_tours.npy"):
            info = zf.getinfo(name)
            if info.compress_type != zipfile.ZIP_STORED:
                # Compressed fallback
                d = np.load(path)
                return d["coords"], d["opt_tours"]
            with open(path, "rb") as f:
                # Local file header is 30 bytes + filename_len + extra_len
                f.seek(info.header_offset + 26)
                fname_len, extra_len = struct.unpack("<HH", f.read(4))
                npy_start = info.header_offset + 30 + fname_len + extra_len
                f.seek(npy_start)
                version = np.lib.format.read_magic(f)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
                else:
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
                data_offset = f.tell()
            order = "F" if fortran else "C"
            arrays[name] = np.memmap(path, dtype=dtype, mode="r", offset=data_offset, shape=shape, order=order)
    return arrays["coords.npy"], arrays["opt_tours.npy"]


class FastTSPDataset(Dataset):
    """
    Exact match to MaskCO TSPDataloader(noise_type='none', data_augment=3, timestep_distribution_k=0):
      - random 2D rotation in [0, 2*pi)
      - random x-reflection (p=0.5)
      - mean-centering & scaling by mean L2 norm (done on GPU for zero CPU overhead!)
      - uniform timestep in [0, 1)
    """
    def __init__(self, npz_path: str):
        self.coords, self.opt_tours = open_npz_memmap(npz_path)
        self.n_instances = self.coords.shape[0]
        self.num_nodes = self.coords.shape[1]

    def __len__(self):
        return self.n_instances

    def __getitem__(self, idx):
        # Copy contiguous slice from mmap (float32 (N,2), int32 (N,))
        c = np.array(self.coords[idx], dtype=np.float32, copy=True)
        t = np.array(self.opt_tours[idx], dtype=np.int32, copy=True)
        return torch.from_numpy(c), torch.from_numpy(t)


def augment_coords_gpu(coords: torch.Tensor, generator=None) -> torch.Tensor:
    """
    Exact GPU equivalent of data_augment=3 + normalize(centering_method='mean'):
      1. Rotate by random theta ~ Uniform(0, 2*pi)
      2. Reflect x with p=0.5
      3. Mean-center and scale by mean L2 norm
    coords: (B, N, 2) float32 on GPU.
    """
    B = coords.shape[0]
    device = coords.device
    theta = torch.rand(B, device=device, dtype=torch.float32, generator=generator) * (2.0 * np.pi)
    cos_t = torch.cos(theta)[:, None]
    sin_t = torch.sin(theta)[:, None]
    x = coords[..., 0]
    y = coords[..., 1]
    # Matches rotate_coords: coord @ [[cos, -sin], [sin, cos]]
    xr = x * cos_t + y * sin_t
    yr = -x * sin_t + y * cos_t
    flip = torch.randint(0, 2, (B, 1), device=device, generator=generator, dtype=torch.int32)
    xr = torch.where(flip.bool(), -xr, xr)
    out = torch.stack([xr, yr], dim=-1)
    out = out - out.mean(dim=-2, keepdim=True)
    norms = torch.linalg.vector_norm(out, ord=2, dim=-1, keepdim=True)
    return out / norms.mean(dim=-2, keepdim=True)
