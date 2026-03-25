"""7-mode Ablation Study."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse, yaml, torch, json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pi_ddpm import UNet, GaussianDiffusion, EMAHelper
from data.dataset import BioSRDataset
from consensus.perturbation import calibrated_noise_perturbation
from consensus.centering import center_samples
from consensus.consensus import apply_suppression
from consensus.sharpening import risk_guided_sharpening
from evaluation.metrics import compute_all_metrics
from pi_ddpm.forward_model import ForwardModel

def load_model(config, ckpt_path, device):
    mc = config['model']
    unet = UNet(in_channels=2, out_channels=mc.get('out_channels', 2),
        base_channels=mc.get('base_channels', 64),
        channel_mults=tuple(mc.get('channel_mults', [1,2,4,8]))).to(device)
    diff = GaussianDiffusion(model=unet, timesteps=mc.get('timesteps', 1000),
        beta_schedule=mc.get('beta_schedule', 'linear'),
        beta_start=mc.get('beta_start', 1e-4),
        beta_end=mc.get('beta_end', 0.02)).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    unet.load_state_dict(ckpt['model_state_dict'])
    ema = EMAHelper(unet)
    ema.load_state_dict(ckpt['ema_state_dict'])
    ema.apply_shadow()
    diff.eval()
    return diff

def run_inference(diff, x_lr, K, strength, config, device):
    cc = config['consensus']
    nt = cc.get('noise_type', 'poisson_gaussian')
    pa = cc.get('poisson_alpha', 1.0)
    rs = cc.get('read_noise_sigma', 0.02)
    ds = config['inference'].get('ddim_steps', 50)
    eta = config['inference'].get('eta', 0.0)
    lr_n = x_lr * 2 - 1
    outs = []
    with torch.no_grad():
        sr = diff.ddim_sample(lr_n, ddim_steps=ds, eta=eta)
        outs.append(((sr+1)/2).clamp(0, 1))
        for _ in range(K):
            xp = calibrated_noise_perturbation(x_lr, strength, nt, pa, rs)
            sr = diff.ddim_sample(xp*2-1, ddim_steps=ds, eta=eta)
            outs.append(((sr+1)/2).clamp(0, 1))
    return torch.stack(outs, dim=0)

def apply_modes(all_srs, config, use_c=True, use_s=True):
    cc = config['consensus']
    # Keep uncentered original for baseline
    sr_original_raw = all_srs[0].clone()
    if use_c:
        all_c = center_samples(all_srs)
    else:
        all_c = all_srs
    sr0 = all_c[0]; mean_sr = all_c.mean(0); risk = all_c.std(0)
    res = {}
    for m in cc['modes']:
        if m == "baseline":
            res[m] = {'sr': sr_original_raw, 'risk_map': risk,
                      'sr_original': sr_original_raw}
            continue
        out, metadata = apply_suppression(m, sr0, all_c, mean_sr, risk, cc)
        if use_s:
            out = risk_guided_sharpening(out, risk, cc.get('sharpening_alpha_max', 0.5))
        out = out.clamp(0, 1)
        res[m] = {'sr': out, 'risk_map': risk, 'sr_original': sr_original_raw}
        if 'freq_risk' in metadata:
            res[m]['freq_risk'] = metadata['freq_risk']
    return res, risk

def avg_m(lst):
    if not lst: return {}
    r = {}
    for k in lst[0]:
        vs = [x[k] for x in lst if k in x]
        if not vs:
            continue
        if isinstance(vs[0], list):
            # Per-band metrics: average element-wise
            r[k] = [float(np.mean([v[i] for v in vs])) for i in range(len(vs[0]))]
        else:
            r[k] = float(np.mean(vs))
    return r

def clean(m):
    """Remove non-serializable tensors, keep scalars and lists."""
    out = {}
    for k, v in m.items():
        if isinstance(v, torch.Tensor):
            continue
        out[k] = v
    return out

def main(args):
    with open(args.config) as f:
        config = yaml.safe_load(f)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42)
    np.random.seed(42)
    diff = load_model(config, args.checkpoint, dev)
    pc = config.get('psf', {})
    fm = ForwardModel(shape=(config['data']['patch_size'],)*2,
        wavelength=pc.get('wavelength', 525), na=pc.get('na', 1.49),
        pixel_size=pc.get('pixel_size', 32.5)).to(dev)
    cc = config['consensus']
    odir = Path(args.output_dir)/'results'/'ablation'
    odir.mkdir(parents=True, exist_ok=True)
    R = {}
    # Phase 1
    print("="*60+"\nPhase 1: 7-Mode Comparison\n"+"="*60)
    K, s = 5, 0.5
    snrs = config['data'].get('test_snr_levels', [1,3,5,7,9])
    for snr in snrs:
        print(f"\n--- SNR {snr} ---")
        ds = BioSRDataset(config['data']['root'], split='test', snr_level=snr)
        sr = {m: [] for m in cc['modes']}
        for i in tqdm(range(len(ds)), desc=f"SNR{snr}"):
            lr, gt = ds[i]
            lr = lr.unsqueeze(0).to(dev); gt = gt.unsqueeze(0).to(dev)
            asrs = run_inference(diff, lr, K, s, config, dev)
            mr, rm = apply_modes(asrs, config)
            for m, r in mr.items():
                sr[m].append(clean(compute_all_metrics(r['sr'], gt, lr,
                    risk_map=r['risk_map'], forward_model=fm,
                    sr_original=r.get('sr_original'))))
        R[f'snr_{snr}'] = {}
        for m in cc['modes']:
            a = avg_m(sr[m])
            if a:
                R[f'snr_{snr}'][m] = a
                print(f"  {m:20s} | PSNR:{a.get('psnr',0):.2f} SSIM:{a.get('ssim',0):.4f} RSE:{a.get('rse_mean',0):.4f} Sharp:{a.get('sharpness',0):.6f}")
    # Phase 2: K sweep
    print("\n"+"="*60+"\nPhase 2: K Sweep\n"+"="*60)
    mid = snrs[len(snrs)//2]
    mr = R.get(f'snr_{mid}', {})
    bm = max(mr, key=lambda x: mr[x].get('psnr', 0))
    print(f"Best mode: {bm}")
    ds = BioSRDataset(config['data']['root'], split='test', snr_level=mid)
    ks = {}
    for kv in cc.get('K_values', [3,5,10]):
        kl = []
        for i in tqdm(range(min(len(ds),50)), desc=f"K={kv}"):
            lr, gt = ds[i]; lr = lr.unsqueeze(0).to(dev); gt = gt.unsqueeze(0).to(dev)
            asrs = run_inference(diff, lr, kv, s, config, dev)
            mr2, _ = apply_modes(asrs, config)
            if bm in mr2:
                kl.append(clean(compute_all_metrics(mr2[bm]['sr'], gt, lr,
                    forward_model=fm, sr_original=mr2[bm].get('sr_original'))))
        ks[str(kv)] = avg_m(kl)
        print(f"  K={kv}: PSNR={ks[str(kv)].get('psnr',0):.2f}")
    R['k_sweep'] = ks
    # Phase 3: Strength sweep
    print("\n"+"="*60+"\nPhase 3: Strength Sweep\n"+"="*60)
    ss = {}
    for sv in cc.get('perturbation_strengths', [0.3,0.5,0.7]):
        sl = []
        for i in tqdm(range(min(len(ds),50)), desc=f"s={sv}"):
            lr, gt = ds[i]; lr = lr.unsqueeze(0).to(dev); gt = gt.unsqueeze(0).to(dev)
            asrs = run_inference(diff, lr, 5, sv, config, dev)
            mr2, _ = apply_modes(asrs, config)
            if bm in mr2:
                sl.append(clean(compute_all_metrics(mr2[bm]['sr'], gt, lr,
                    forward_model=fm, sr_original=mr2[bm].get('sr_original'))))
        ss[str(sv)] = avg_m(sl)
        print(f"  s={sv}: PSNR={ss[str(sv)].get('psnr',0):.2f}")
    R['strength_sweep'] = ss
    # Phase 4: Centering/Sharpening
    print("\n"+"="*60+"\nPhase 4: Centering+Sharpening\n"+"="*60)
    cs = {}
    for label, uc, us in [("no_c_no_s",False,False),("c_only",True,False),
                           ("s_only",False,True),("c_and_s",True,True)]:
        cl = []
        for i in tqdm(range(min(len(ds),50)), desc=label):
            lr, gt = ds[i]; lr = lr.unsqueeze(0).to(dev); gt = gt.unsqueeze(0).to(dev)
            asrs = run_inference(diff, lr, 5, s, config, dev)
            mr2, _ = apply_modes(asrs, config, use_c=uc, use_s=us)
            if bm in mr2:
                cl.append(clean(compute_all_metrics(mr2[bm]['sr'], gt, lr,
                    forward_model=fm, sr_original=mr2[bm].get('sr_original'))))
        cs[label] = avg_m(cl)
        print(f"  {label}: PSNR={cs[label].get('psnr',0):.2f}")
    R['centering_sharpening_ablation'] = cs
    with open(odir/'ablation_results.json', 'w') as f:
        json.dump(R, f, indent=2)
    print(f"\nSaved to {odir/'ablation_results.json'}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/config.yaml')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--output_dir', type=str, default='outputs/')
    main(p.parse_args())
