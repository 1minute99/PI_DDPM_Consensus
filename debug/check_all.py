"""Sanity check: data, model, consensus, evaluation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch, yaml

def check_data():
    print("=" * 50)
    print("1. DATA CHECK")
    print("=" * 50)
    from data.dataset import BioSRDataset
    cfg_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'config.yaml')
    with open(cfg_path, 'r') as f:
        config = yaml.safe_load(f)
    root = config['data']['root']
    try:
        ds = BioSRDataset(root, split='train')
        print(f"  Train: {len(ds)} samples")
        wf, gt = ds[0]
        print(f"  WF: {wf.shape}, range [{wf.min():.4f}, {wf.max():.4f}]")
        print(f"  GT: {gt.shape}, range [{gt.min():.4f}, {gt.max():.4f}]")
        try:
            ds_v = BioSRDataset(root, split='validate')
            print(f"  Validate: {len(ds_v)} samples")
        except AssertionError:
            print("  Validate: 0 valid samples (data incomplete)")
        ds_t = BioSRDataset(root, split='test', snr_level=1)
        print(f"  Test SNR1: {len(ds_t)} samples")
    except Exception as e:
        print(f"  FAIL: {e}")
        return False
    print("  PASS")
    return True

def check_model():
    print("\n" + "=" * 50)
    print("2. MODEL CHECK")
    print("=" * 50)
    from pi_ddpm import UNet, GaussianDiffusion, ForwardModel
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {dev}")
    try:
        unet = UNet(in_channels=2, out_channels=2, base_channels=64,
                     channel_mults=(1, 2, 4, 8)).to(dev)
        n = sum(p.numel() for p in unet.parameters())
        print(f"  UNet params: {n:,}")
        out = unet(torch.randn(1, 2, 128, 128, device=dev),
                    torch.tensor([0.5], device=dev))
        print(f"  UNet out: {out.shape}")
        assert out.shape == (1, 2, 128, 128)
    except Exception as e:
        print(f"  UNet FAIL: {e}")
        return False
    try:
        diff = GaussianDiffusion(model=unet, timesteps=1000).to(dev)
        losses = diff.training_losses(
            torch.randn(1, 1, 128, 128, device=dev),
            torch.randn(1, 1, 128, 128, device=dev))
        print(f"  Loss: {losses['loss'].item():.4f}")
    except Exception as e:
        print(f"  Diffusion FAIL: {e}")
        return False
    try:
        fm = ForwardModel(shape=(128, 128)).to(dev)
        out = fm.degrade(torch.randn(1, 1, 128, 128, device=dev))
        print(f"  ForwardModel: {out.shape}")
    except Exception as e:
        print(f"  ForwardModel FAIL: {e}")
        return False
    print("  PASS")
    return True

def check_consensus():
    print("\n" + "=" * 50)
    print("3. CONSENSUS CHECK")
    print("=" * 50)
    from consensus.perturbation import calibrated_noise_perturbation
    from consensus.centering import center_samples
    from consensus.consensus import apply_suppression
    from consensus.sharpening import risk_guided_sharpening
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        x = torch.rand(1, 1, 128, 128, device=dev)
        xp = calibrated_noise_perturbation(x, strength=0.5)
        print(f"  Perturbation OK")
        all_srs = torch.rand(6, 1, 1, 128, 128, device=dev)
        all_c = center_samples(all_srs)
        print(f"  Centering OK")
        sr_orig = all_c[0]
        mean_sr = all_c.mean(dim=0)
        risk = all_c.std(dim=0)
        cfg = {'threshold': None, 'sigma_max': 2.0, 'freq_bands': 8,
               'ema_iters': 3, 'ema_decay': 0.95}
        modes = ["baseline", "mean", "hard_mask", "risk_weighted",
                 "spatial_blur", "freq_selective", "ema_reweighted"]
        for m in modes:
            r, _ = apply_suppression(m, sr_orig, all_c, mean_sr, risk, cfg)
            print(f"  {m}: OK")
        s = risk_guided_sharpening(sr_orig, risk, alpha_max=0.5)
        print(f"  Sharpening OK")
    except Exception as e:
        print(f"  FAIL: {e}")
        return False
    print("  PASS")
    return True

def check_evaluation():
    print("\n" + "=" * 50)
    print("4. EVALUATION CHECK")
    print("=" * 50)
    from evaluation.metrics import (compute_psnr, compute_ssim,
        compute_sharpness, compute_squirrel_rse, compute_all_metrics)
    try:
        p = torch.rand(1, 1, 128, 128)
        g = torch.rand(1, 1, 128, 128)
        lr = torch.rand(1, 1, 128, 128)
        print(f"  PSNR: {compute_psnr(p, g):.2f}")
        print(f"  SSIM: {compute_ssim(p, g):.4f}")
        print(f"  Sharp: {compute_sharpness(p):.6f}")
        _, rse = compute_squirrel_rse(p, lr)
        print(f"  RSE: {rse:.6f}")
        am = compute_all_metrics(p, g, lr)
        print(f"  Keys: {list(am.keys())}")
    except Exception as e:
        print(f"  FAIL: {e}")
        return False
    print("  PASS")
    return True

def check_gpu():
    print("\n" + "=" * 50)
    print("5. GPU CHECK")
    print("=" * 50)
    if torch.cuda.is_available():
        print(f"  {torch.cuda.get_device_name(0)}")
        print(f"  {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
        print("  PASS")
    else:
        print("  No GPU (CPU mode)")
        print("  WARN")
    return True

if __name__ == '__main__':
    print("PI-DDPM + Consensus - Sanity Check\n")
    res = {}
    res['data'] = check_data()
    res['model'] = check_model()
    res['consensus'] = check_consensus()
    res['evaluation'] = check_evaluation()
    res['gpu'] = check_gpu()
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    ok = all(res.values())
    for k, v in res.items():
        print(f"  {k:15s}: {'PASS' if v else 'FAIL'}")
    print(f"\n{'All passed!' if ok else 'Some failed.'}")
