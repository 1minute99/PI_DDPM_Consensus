"""Generate all paper figures from ablation results."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse, json, yaml, torch
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from pi_ddpm import UNet, GaussianDiffusion, EMAHelper
from data.dataset import BioSRDataset
from consensus.consensus import full_pipeline
from consensus.perturbation import calibrated_noise_perturbation
from consensus.centering import center_samples
from consensus.consensus import apply_suppression
from consensus.sharpening import risk_guided_sharpening

MODES = ["baseline","mean","hard_mask","risk_weighted",
         "spatial_blur","freq_selective","ema_reweighted"]
MODE_LABELS = ["Baseline","Mean","Hard Mask","Risk-Weighted",
               "Spatial Blur","Freq-Selective","EMA-Reweight"]
COLORS = ['#999999','#e41a1c','#ff7f00','#4daf4a',
          '#377eb8','#984ea3','#a65628']

def load_results(d):
    with open(Path(d)/'ablation'/'ablation_results.json') as f:
        return json.load(f)

def get_snr_keys(res):
    return sorted([k for k in res if k.startswith('snr_')],
                  key=lambda x: int(x.split('_')[1]))

def get_snr_vals(res):
    return [int(k.split('_')[1]) for k in get_snr_keys(res)]

def get_avg(res):
    sks = get_snr_keys(res)
    avg = {}
    for m in MODES:
        vs = {}
        for sk in sks:
            d = res.get(sk, {}).get(m, {})
            for k, v in d.items():
                if isinstance(v, (int, float)):
                    vs.setdefault(k, []).append(v)
                elif isinstance(v, list):
                    vs.setdefault(k, []).append(v)
        avg[m] = {}
        for k, vlist in vs.items():
            if isinstance(vlist[0], list):
                avg[m][k] = [float(np.mean([v[i] for v in vlist]))
                             for i in range(len(vlist[0]))]
            else:
                avg[m][k] = float(np.mean(vlist))
    return avg


# ===== Figure 1: Sharpness vs RSE Scatter (MAIN RESULT) =====
def fig_sharpness_vs_rse(res, od):
    """Main result figure: Pareto front of Sharpness vs RSE."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sks = get_snr_keys(res)

    for i, m in enumerate(MODES):
        sharp_vals = [res[sk].get(m, {}).get('sharpness', 0) for sk in sks]
        rse_vals = [res[sk].get(m, {}).get('rse_mean', 0) for sk in sks]
        ax.scatter(rse_vals, sharp_vals, c=COLORS[i], label=MODE_LABELS[i],
                   s=80, edgecolors='k', linewidths=0.5, zorder=3, marker='o')

    # Arrow showing ideal direction
    ax.annotate('', xy=(0.034, 0.008), xytext=(0.042, 0.06),
                arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax.text(0.033, 0.035, 'Ideal\n(low RSE,\nlow sharpness loss)', fontsize=7,
            color='green', ha='center')

    ax.set_xlabel('RSE (Hallucination)', fontsize=11)
    ax.set_ylabel('Sharpness (Laplacian Variance)', fontsize=11)
    ax.set_title('Sharpness vs Hallucination Trade-off', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(od/'fig1_sharpness_vs_rse.png', dpi=200, bbox_inches='tight')
    plt.savefig(od/'fig1_sharpness_vs_rse.pdf', bbox_inches='tight')
    plt.close()


# ===== Figure 2: Bar chart comparison =====
def fig_bar_comparison(res, od):
    avg = get_avg(res)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    x = np.arange(len(MODES))
    metrics = [('psnr', 'PSNR (dB)', True), ('ssim', 'SSIM', True),
               ('rse_mean', 'RSE', False), ('sharpness', 'Sharpness', False)]

    for ax, (met, title, higher_better) in zip(axes, metrics):
        vals = [avg[m].get(met, 0) for m in MODES]
        bars = ax.bar(x, vals, color=COLORS, edgecolor='k', linewidth=0.5)
        best_idx = np.argmax(vals) if higher_better else np.argmin(vals)
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(2.5)
        ax.set_xticks(x)
        ax.set_xticklabels(MODE_LABELS, rotation=45, ha='right', fontsize=7)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        # Add value labels
        for j, v in enumerate(vals):
            ax.text(j, v, f'{v:.3f}' if met != 'psnr' else f'{v:.2f}',
                    ha='center', va='bottom', fontsize=6)

    plt.tight_layout()
    plt.savefig(od/'fig2_bar_comparison.png', dpi=200, bbox_inches='tight')
    plt.close()


# ===== Figure 3: SNR sensitivity =====
def fig_snr_sensitivity(res, od):
    sks = get_snr_keys(res)
    snrs = get_snr_vals(res)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics = [('psnr', 'PSNR (dB)'), ('ssim', 'SSIM'), ('rse_mean', 'RSE')]

    for ax, (met, ylabel) in zip(axes, metrics):
        for i, m in enumerate(MODES):
            vals = [res[sk].get(m, {}).get(met, 0) for sk in sks]
            ax.plot(snrs, vals, 'o-', color=COLORS[i], label=MODE_LABELS[i],
                    ms=5, linewidth=1.5)
        ax.set_xlabel('SNR Level', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(fontsize=6, ncol=2)
        ax.grid(alpha=0.3)

    plt.suptitle('Performance Across SNR Levels', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(od/'fig3_snr_sensitivity.png', dpi=200, bbox_inches='tight')
    plt.close()


# ===== Figure 4: Frequency preservation ratio per mode =====
def fig_freq_preservation(res, od):
    avg = get_avg(res)
    fig, ax = plt.subplots(figsize=(8, 5))
    n_bands = 8
    x = np.arange(n_bands)
    width = 0.12

    for i, m in enumerate(MODES):
        fp = avg[m].get('freq_preservation', [1.0]*n_bands)
        offset = (i - len(MODES)/2) * width
        ax.bar(x + offset, fp, width, color=COLORS[i], label=MODE_LABELS[i],
               edgecolor='k', linewidth=0.3)

    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Perfect preservation')
    ax.set_xlabel('Frequency Band (low → high)', fontsize=11)
    ax.set_ylabel('Energy Preservation Ratio', fontsize=11)
    ax.set_title('Frequency Preservation Ratio Per Mode', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Band {i+1}' for i in range(n_bands)], fontsize=8)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 2.2)
    plt.tight_layout()
    plt.savefig(od/'fig4_freq_preservation.png', dpi=200, bbox_inches='tight')
    plt.close()


# ===== Figure 5: K and Strength sweeps =====
def fig_hyperparameter_sweep(res, od):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))

    # K sweep
    if 'k_sweep' in res:
        d = res['k_sweep']
        ks = sorted(d, key=int)
        kv = [int(k) for k in ks]
        axes[0].plot(kv, [d[k].get('psnr', 0) for k in ks], 'bo-', ms=8, linewidth=2)
        axes[0].set(xlabel='K (Perturbations)', ylabel='PSNR (dB)')
        axes[0].set_title('K vs PSNR', fontweight='bold')
        axes[0].grid(alpha=0.3)

        axes[1].plot(kv, [d[k].get('rse_mean', 0) for k in ks], 'ro-', ms=8, linewidth=2)
        axes[1].set(xlabel='K (Perturbations)', ylabel='RSE')
        axes[1].set_title('K vs RSE', fontweight='bold')
        axes[1].grid(alpha=0.3)

    # Strength sweep
    if 'strength_sweep' in res:
        d = res['strength_sweep']
        ss = sorted(d, key=float)
        sv = [float(s) for s in ss]
        axes[2].plot(sv, [d[s].get('psnr', 0) for s in ss], 'go-', ms=8, linewidth=2)
        axes[2].set(xlabel='Perturbation Strength', ylabel='PSNR (dB)')
        axes[2].set_title('Strength vs PSNR', fontweight='bold')
        axes[2].grid(alpha=0.3)

        axes[3].plot(sv, [d[s].get('rse_mean', 0) for s in ss], 'mo-', ms=8, linewidth=2)
        axes[3].set(xlabel='Perturbation Strength', ylabel='RSE')
        axes[3].set_title('Strength vs RSE', fontweight='bold')
        axes[3].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(od/'fig5_hyperparameter_sweep.png', dpi=200, bbox_inches='tight')
    plt.close()


# ===== Figure 6: Centering/Sharpening ablation =====
def fig_centering_sharpening(res, od):
    if 'centering_sharpening_ablation' not in res:
        return
    d = res['centering_sharpening_ablation']
    labels = list(d.keys())
    nice_labels = ['Neither', 'Centering\nOnly', 'Sharpening\nOnly', 'Both']

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = np.arange(len(labels))
    colors_cs = ['#d9d9d9', '#74c476', '#6baed6', '#9e9ac8']

    for ax, (met, title) in zip(axes, [('psnr', 'PSNR (dB)'),
                                        ('rse_mean', 'RSE'),
                                        ('ssim', 'SSIM')]):
        vals = [d[l].get(met, 0) for l in labels]
        bars = ax.bar(x, vals, color=colors_cs, edgecolor='k', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(nice_labels, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for j, v in enumerate(vals):
            ax.text(j, v, f'{v:.3f}' if met != 'psnr' else f'{v:.2f}',
                    ha='center', va='bottom', fontsize=8)

    plt.suptitle('Centering + Sharpening Ablation', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(od/'fig6_centering_sharpening.png', dpi=200, bbox_inches='tight')
    plt.close()


# ===== Figure 7: PSNR heatmap =====
def fig_heatmap(res, od):
    sks = get_snr_keys(res)
    snr_labels = [f'SNR {k.split("_")[1]}' for k in sks]
    data = np.array([[res.get(sk, {}).get(m, {}).get('psnr', 0)
                       for sk in sks] for m in MODES])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(data, aspect='auto', cmap='RdYlGn', vmin=data.min()-0.5, vmax=data.max()+0.5)
    ax.set_yticks(range(len(MODES)))
    ax.set_yticklabels(MODE_LABELS, fontsize=9)
    ax.set_xticks(range(len(sks)))
    ax.set_xticklabels(snr_labels, fontsize=9)
    plt.colorbar(im, label='PSNR (dB)')

    for i in range(len(MODES)):
        for j in range(len(sks)):
            ax.text(j, i, f'{data[i,j]:.2f}', ha='center', va='center',
                    fontsize=8, fontweight='bold',
                    color='white' if data[i,j] < data.mean() else 'black')

    ax.set_title('PSNR Across Modes and SNR Levels', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(od/'fig7_heatmap.png', dpi=200, bbox_inches='tight')
    plt.close()


# ===== Figure 8: Visual comparison grid =====
def fig_visual_grid(config_path, ckpt_path, od):
    """Generate 7-mode visual comparison on sample images."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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

    cc = config.get('consensus', {})
    ds = BioSRDataset(config['data']['root'], split='validate')

    torch.manual_seed(42)
    n_samples = 3
    # columns: LR, GT, baseline, mean, risk_weighted, freq_selective, risk_map
    n_cols = 7
    fig, axes = plt.subplots(n_samples, n_cols, figsize=(n_cols*2.2, n_samples*2.2))

    col_titles = ['LR Input', 'Ground Truth', 'Baseline', 'Mean',
                  'Risk-Weighted', 'Freq-Selective', 'Risk Map']

    for i in range(n_samples):
        lr, gt = ds[i]
        lr = lr.unsqueeze(0).to(device)
        gt = gt.unsqueeze(0).to(device)

        # Run consensus
        K = 5
        nt = cc.get('noise_type', 'poisson_gaussian')
        pa = cc.get('poisson_alpha', 1.0)
        rs = cc.get('read_noise_sigma', 0.02)
        ds_steps = config['inference'].get('ddim_steps', 100)

        outs = []
        with torch.no_grad():
            sr = diff.ddim_sample(lr*2-1, ddim_steps=ds_steps)
            outs.append(((sr+1)/2).clamp(0, 1))
            for _ in range(K):
                xp = calibrated_noise_perturbation(lr, 0.5, nt, pa, rs)
                sr = diff.ddim_sample(xp*2-1, ddim_steps=ds_steps)
                outs.append(((sr+1)/2).clamp(0, 1))

        all_srs = torch.stack(outs, dim=0)
        sr_raw = all_srs[0].clone()
        all_c = center_samples(all_srs)
        sr0 = all_c[0]; mean_sr = all_c.mean(0); risk = all_c.std(0)

        # Apply modes
        rw_out, _ = apply_suppression('risk_weighted', sr0, all_c, mean_sr, risk, cc)
        rw_out = risk_guided_sharpening(rw_out, risk, cc.get('sharpening_alpha_max', 0.5)).clamp(0, 1)

        fs_out, _ = apply_suppression('freq_selective', sr0, all_c, mean_sr, risk, cc)
        fs_out = risk_guided_sharpening(fs_out, risk, cc.get('sharpening_alpha_max', 0.5)).clamp(0, 1)

        mean_out = mean_sr.clamp(0, 1)

        images = [lr, gt, sr_raw, mean_out, rw_out, fs_out, risk]
        for j, img in enumerate(images):
            ax = axes[i, j] if n_samples > 1 else axes[j]
            arr = img[0, 0].detach().cpu().numpy()
            if j == n_cols - 1:  # risk map
                ax.imshow(arr, cmap='hot', vmin=0)
            else:
                ax.imshow(arr, cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if i == 0:
                ax.set_title(col_titles[j], fontsize=9, fontweight='bold')

    plt.suptitle('7-Mode Visual Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(od/'fig8_visual_grid.png', dpi=200, bbox_inches='tight')
    plt.close()


def main(args):
    res = load_results(args.results_dir)
    od = Path(args.output_dir)
    od.mkdir(parents=True, exist_ok=True)

    print("Generating figures...")
    figs = [
        ("Fig 1: Sharpness vs RSE (main result)", fig_sharpness_vs_rse),
        ("Fig 2: Bar comparison", fig_bar_comparison),
        ("Fig 3: SNR sensitivity", fig_snr_sensitivity),
        ("Fig 4: Frequency preservation", fig_freq_preservation),
        ("Fig 5: K & Strength sweep", fig_hyperparameter_sweep),
        ("Fig 6: Centering/Sharpening ablation", fig_centering_sharpening),
        ("Fig 7: PSNR heatmap", fig_heatmap),
    ]

    for name, fn in figs:
        try:
            fn(res, od)
            print(f"  {name} ... OK")
        except Exception as e:
            print(f"  {name} ... FAILED: {e}")

    # Fig 8 needs model
    if args.checkpoint and args.config:
        try:
            print("  Fig 8: Visual grid (running inference)...")
            fig_visual_grid(args.config, args.checkpoint, od)
            print("  Fig 8: Visual grid ... OK")
        except Exception as e:
            print(f"  Fig 8: Visual grid ... FAILED: {e}")

    print(f"\nAll figures saved to {od}/")
    print("Files:", sorted([f.name for f in od.glob('*.png')]))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', default='outputs/results')
    p.add_argument('--output_dir', default='outputs/figures/')
    p.add_argument('--config', default='configs/config.yaml')
    p.add_argument('--checkpoint', default='outputs/checkpoints/best.pt')
    main(p.parse_args())
