"""Single-image SR inference."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse, yaml, torch, tifffile
from pathlib import Path
from pi_ddpm import UNet, GaussianDiffusion, EMAHelper
from consensus.consensus import full_pipeline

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

def main(args):
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    diff = load_model(config, args.checkpoint, device)
    lr_np = tifffile.imread(args.input).astype('float32')
    lr_np = (lr_np - lr_np.min()) / (lr_np.max() - lr_np.min() + 1e-8)
    x_lr = torch.from_numpy(lr_np).unsqueeze(0).unsqueeze(0).to(device)
    cc = config.get('consensus', {})
    mode = args.mode or cc.get('default_mode', 'freq_selective')
    K = args.K or 5
    strength = args.strength or 0.5
    print(f"mode={mode}, K={K}, strength={strength}")
    if args.no_consensus:
        with torch.no_grad():
            sr = diff.ddim_sample(x_lr*2-1,
                ddim_steps=config['inference'].get('ddim_steps', 50),
                eta=config['inference'].get('eta', 0.0))
            sr = ((sr+1)/2).clamp(0, 1)
        risk_map = None
    else:
        # full_pipeline expects x_lr in [0,1], returns sr in [0,1]
        sr, risk_map, _, _ = full_pipeline(diff, x_lr, K=K, strength=strength,
            mode=mode, use_centering=cc.get('centering', True),
            use_sharpening=cc.get('sharpening', True), config=cc)
        sr = sr.clamp(0, 1)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    tifffile.imwrite(str(out/f'{stem}_sr.tif'), sr[0,0].cpu().numpy())
    if risk_map is not None:
        tifffile.imwrite(str(out/f'{stem}_risk.tif'), risk_map[0,0].cpu().numpy())
    print("Done.")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=str, required=True)
    p.add_argument('--config', type=str, default='configs/config.yaml')
    p.add_argument('--checkpoint', type=str, required=True)
    p.add_argument('--output_dir', type=str, default='outputs/inference/')
    p.add_argument('--mode', type=str, default=None)
    p.add_argument('--K', type=int, default=None)
    p.add_argument('--strength', type=float, default=None)
    p.add_argument('--no_consensus', action='store_true')
    main(p.parse_args())
