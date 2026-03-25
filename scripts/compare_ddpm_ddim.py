"""Compare DDPM vs DDIM sampling PSNR using previous best checkpoint."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch, yaml, time
import numpy as np
from torch.utils.data import DataLoader
from pi_ddpm import UNet, GaussianDiffusion, EMAHelper
from data.dataset import BioSRDataset

config = yaml.safe_load(open('configs/config.yaml'))
device = torch.device('cuda')

mcfg = config['model']
unet = UNet(in_channels=2, out_channels=mcfg.get('out_channels', 2),
    base_channels=mcfg.get('base_channels', 64),
    channel_mults=tuple(mcfg.get('channel_mults', [1,2,4,8]))).to(device)
diffusion = GaussianDiffusion(model=unet, timesteps=mcfg.get('timesteps', 1000),
    beta_schedule=mcfg.get('beta_schedule', 'linear'),
    beta_start=mcfg.get('beta_start', 1e-4),
    beta_end=mcfg.get('beta_end', 0.02)).to(device)

ckpt = torch.load('outputs/checkpoints/best.pt', map_location=device, weights_only=False)
ema = EMAHelper(unet, decay=0.9999)
ema.load_state_dict(ckpt['ema_state_dict'])
ema.apply_shadow()
unet.eval()

print(f"Loaded best.pt from iter {ckpt.get('iteration', '?')}, "
      f"reported PSNR: {ckpt.get('best_val_psnr', '?'):.2f} dB\n")

val_dataset = BioSRDataset(config['data']['root'], split='validate')
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

N_SAMPLES = 20
inf_cfg = config.get('inference', {})

@torch.no_grad()
def eval_ddim(steps, nu_lr=0.01):
    psnrs = []
    t0 = time.time()
    for i, (wf, gt) in enumerate(val_loader):
        if i >= N_SAMPLES: break
        wf, gt = wf.to(device), gt.to(device)
        sr = diffusion.ddim_sample(wf * 2 - 1, ddim_steps=steps, eta=0.0, nu_lr=nu_lr)
        sr = ((sr + 1) / 2).clamp(0, 1)
        mse = ((sr - gt) ** 2).mean()
        psnrs.append((10 * torch.log10(1.0 / mse)).item() if mse > 0 else 0)
    elapsed = time.time() - t0
    return np.mean(psnrs), np.std(psnrs), elapsed

@torch.no_grad()
def eval_ddpm(timesteps=2000, nu_lr=0.01):
    psnrs = []
    t0 = time.time()
    for i, (wf, gt) in enumerate(val_loader):
        if i >= N_SAMPLES: break
        wf, gt = wf.to(device), gt.to(device)
        sr = diffusion.ddpm_sample(wf * 2 - 1, timesteps_test=timesteps,
                                    smooth_factor=inf_cfg.get('smooth_factor', 0.01),
                                    nu_lr=nu_lr,
                                    reg_type=inf_cfg.get('reg_type', 'l1'))
        sr = ((sr + 1) / 2).clamp(0, 1)
        mse = ((sr - gt) ** 2).mean()
        psnrs.append((10 * torch.log10(1.0 / mse)).item() if mse > 0 else 0)
        if (i + 1) % 5 == 0:
            print(f"  DDPM: {i+1}/{N_SAMPLES} done, running avg: {np.mean(psnrs):.2f} dB")
    elapsed = time.time() - t0
    return np.mean(psnrs), np.std(psnrs), elapsed

print(f"=== Comparing on {N_SAMPLES} val samples ===\n")

# DDIM variants
for nu in [0.0, 0.01, 0.05]:
    m, s, t = eval_ddim(50, nu_lr=nu)
    print(f"DDIM  50 steps (nu_lr={nu}):   {m:.2f} +/- {s:.2f} dB  ({t:.1f}s)")

# DDPM with beta clip fix
print("\nRunning DDPM 2000 steps (trained schedule + beta clip)...")
m, s, t = eval_ddpm(2000, nu_lr=0.01)
print(f"DDPM 2000 steps (nu_lr=0.01):  {m:.2f} +/- {s:.2f} dB  ({t:.1f}s)")
