"""PI-DDPM Training Script."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse, yaml, torch, time, logging
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from pi_ddpm import UNet, GaussianDiffusion, ForwardModel, EMAHelper
from data.dataset import BioSRDataset

def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[logging.FileHandler(os.path.join(log_dir, 'train.log')),
                  logging.StreamHandler()])
    return logging.getLogger(__name__)

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_checkpoint(path, model, optimizer, ema, scheduler, scaler, iteration, best_psnr):
    torch.save({'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ema_state_dict': ema.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'iteration': iteration, 'best_val_psnr': best_psnr}, str(path))

@torch.no_grad()
def validate(diffusion, val_loader, device, config, writer=None, iteration=0,
             max_samples=50, save_dir=None):
    diffusion.model.eval()
    psnr_vals = []
    vis_saved = False
    for i, (lr_img, gt_img) in enumerate(val_loader):
        if i >= max_samples:
            break
        lr_img = lr_img.to(device)
        gt_img = gt_img.to(device)
        lr_norm = lr_img * 2 - 1
        inf_cfg = config.get('inference', {})
        sr = diffusion.ddim_sample(lr_norm, ddim_steps=inf_cfg.get('ddim_steps', 50),
                                    eta=inf_cfg.get('eta', 0.0),
                                    nu_lr=inf_cfg.get('nu_lr', 0.01))
        sr = ((sr + 1) / 2).clamp(0, 1)
        for b in range(sr.shape[0]):
            mse = ((sr[b] - gt_img[b]) ** 2).mean()
            psnr = (10 * torch.log10(1.0 / mse)).item() if mse > 0 else float('inf')
            psnr_vals.append(psnr)
        # Save visual samples (first batch only)
        if not vis_saved:
            n_vis = min(4, sr.shape[0])
            if writer is not None:
                for j in range(n_vis):
                    grid = torch.cat([lr_img[j], sr[j], gt_img[j],
                                      (sr[j] - gt_img[j]).abs()], dim=-1)
                    writer.add_image(f'val/sample_{j}_LR_SR_GT_Err',
                                     grid.clamp(0, 1), iteration)
            if save_dir is not None:
                import tifffile
                vis_dir = Path(save_dir) / f'vis_iter_{iteration:07d}'
                vis_dir.mkdir(parents=True, exist_ok=True)
                for j in range(n_vis):
                    tifffile.imwrite(str(vis_dir / f'{j:02d}_lr.tif'),
                                     lr_img[j, 0].cpu().numpy())
                    tifffile.imwrite(str(vis_dir / f'{j:02d}_sr.tif'),
                                     sr[j, 0].cpu().numpy())
                    tifffile.imwrite(str(vis_dir / f'{j:02d}_gt.tif'),
                                     gt_img[j, 0].cpu().numpy())
            vis_saved = True
    return np.mean(psnr_vals) if psnr_vals else 0.0

def main(args):
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / 'checkpoints'
    log_dir = output_dir / 'logs'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(log_dir))
    writer = SummaryWriter(log_dir=str(log_dir))
    logger.info(f"Device: {device}")
    train_dataset = BioSRDataset(config['data']['root'], split='train', transform=True)
    val_dataset = BioSRDataset(config['data']['root'], split='validate')
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'],
        shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'],
        shuffle=False, num_workers=2, pin_memory=True)
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    mcfg = config['model']
    unet = UNet(in_channels=2, out_channels=mcfg.get('out_channels', 2),
        base_channels=mcfg.get('base_channels', 64),
        channel_mults=tuple(mcfg.get('channel_mults', [1,2,4,8]))).to(device)
    diffusion = GaussianDiffusion(model=unet, timesteps=mcfg.get('timesteps', 1000),
        beta_schedule=mcfg.get('beta_schedule', 'linear'),
        beta_start=mcfg.get('beta_start', 1e-4),
        beta_end=mcfg.get('beta_end', 0.02)).to(device)
    pcfg = config.get('psf', {})
    forward_model = ForwardModel(
        shape=(config['data']['patch_size'], config['data']['patch_size']),
        wavelength=pcfg.get('wavelength', 525), na=pcfg.get('na', 1.49),
        pixel_size=pcfg.get('pixel_size', 32.5)).to(device)
    tcfg = config['training']
    optimizer = torch.optim.Adam(unet.parameters(), lr=tcfg['learning_rate'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
        step_size=tcfg.get('lr_decay_step', 100000),
        gamma=tcfg.get('lr_decay_factor', 0.5))
    ema = EMAHelper(unet, decay=tcfg.get('ema_decay', 0.9999))
    use_fp16 = tcfg.get('fp16', True) and torch.cuda.is_available()
    scaler = GradScaler('cuda', enabled=use_fp16)
    start_iter, best_val_psnr = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        unet.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        ema.load_state_dict(ckpt['ema_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if 'scaler_state_dict' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_iter = ckpt.get('iteration', 0)
        best_val_psnr = ckpt.get('best_val_psnr', 0.0)
        logger.info(f"Resumed from iter {start_iter}")
    total_iters = tcfg['total_iterations']
    grad_clip = tcfg.get('gradient_clip', 1.0)
    save_every = tcfg.get('save_every', 10000)
    eval_every = tcfg.get('eval_every', 5000)
    train_iter = iter(train_loader)
    unet.train()
    logger.info(f"Training {start_iter} -> {total_iters}")
    t0 = time.time()
    for it in range(start_iter, total_iters):
        try:
            lr_img, gt_img = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            lr_img, gt_img = next(train_iter)
        lr_img, gt_img = lr_img.to(device), gt_img.to(device)
        optimizer.zero_grad()
        with autocast('cuda', enabled=use_fp16):
            losses = diffusion.training_losses(gt_img*2-1, lr_img*2-1, forward_model)
            loss = losses['loss']
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), grad_clip)
        scaler.step(optimizer); scaler.update(); scheduler.step(); ema.update()
        if it % 100 == 0:
            spd = (it - start_iter + 1) / (time.time() - t0 + 1e-8)
            logger.info(f"Iter {it}/{total_iters} | Loss: {loss.item():.6f} | "
                f"Noise: {losses['noise_loss'].item():.6f} | "
                f"Grad: {losses['grad_loss'].item():.6f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e} | {spd:.1f} it/s")
            writer.add_scalar('train/loss', loss.item(), it)
        if it > 0 and it % eval_every == 0:
            ema.apply_shadow()
            vp = validate(diffusion, val_loader, device, config,
                          writer=writer, iteration=it,
                          save_dir=str(output_dir / 'samples'))
            logger.info(f"Val PSNR: {vp:.2f} dB")
            writer.add_scalar('val/psnr', vp, it)
            if vp > best_val_psnr:
                best_val_psnr = vp
                save_checkpoint(ckpt_dir/'best.pt', unet, optimizer, ema, scheduler, scaler, it, best_val_psnr)
            ema.restore()
            unet.train()
        if it > 0 and it % save_every == 0:
            save_checkpoint(ckpt_dir/f'ckpt_{it:07d}.pt', unet, optimizer, ema, scheduler, scaler, it, best_val_psnr)
    save_checkpoint(ckpt_dir/'final.pt', unet, optimizer, ema, scheduler, scaler, total_iters, best_val_psnr)
    logger.info(f"Done. Best PSNR: {best_val_psnr:.2f} dB")
    writer.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--output_dir', type=str, default='outputs/')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()
    main(args)
