"""Evaluation summary from ablation results."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse, json
import numpy as np
from pathlib import Path

MODES = ["baseline", "mean", "hard_mask", "risk_weighted",
         "spatial_blur", "freq_selective", "ema_reweighted"]
METRICS = ['psnr', 'ssim', 'rse_mean', 'sharpness', 'risk_rse_corr']

def print_table(title, data, modes, keys):
    print(f"\n{'='*80}\n  {title}\n{'='*80}")
    hdr = f"{'Mode':<20}" + "".join(f" | {k:>10}" for k in keys)
    print(hdr); print("-" * len(hdr))
    for m in modes:
        if m not in data: continue
        row = f"{m:<20}"
        for k in keys:
            v = data[m].get(k, 0)
            fmt = '.2f' if k == 'psnr' else '.4f' if k == 'ssim' else '.6f'
            row += f" | {v:>10{fmt}}"
        print(row)

def main(args):
    rp = Path(args.results_dir) / 'ablation' / 'ablation_results.json'
    if not rp.exists():
        print(f"Not found: {rp}"); return
    with open(rp) as f:
        results = json.load(f)
    snr_keys = sorted(k for k in results if k.startswith('snr_'))
    for sk in snr_keys:
        print_table(sk, results[sk], MODES, METRICS)
    avg = {}
    for m in MODES:
        vals = {k: [] for k in METRICS}
        for sk in snr_keys:
            if m in results.get(sk, {}):
                for k in METRICS:
                    v = results[sk][m].get(k)
                    if v is not None: vals[k].append(v)
        avg[m] = {k: np.mean(v) if v else 0 for k, v in vals.items()}
    print_table("Average", avg, MODES, METRICS)
    for metric in ['psnr', 'rse_mean', 'sharpness']:
        asc = metric == 'rse_mean'
        ranked = sorted(avg.items(), key=lambda x: x[1].get(metric, 0), reverse=not asc)
        d = "(lower=better)" if asc else "(higher=better)"
        print(f"\n  {metric} {d}:")
        for i, (m, v) in enumerate(ranked, 1):
            print(f"    {i}. {m:<20} = {v.get(metric,0):.6f}")
    for section, label in [('k_sweep', 'K SWEEP'), ('strength_sweep', 'STRENGTH SWEEP')]:
        if section in results:
            print(f"\n{'='*80}\n  {label}\n{'='*80}")
            for k, v in sorted(results[section].items()):
                print(f"  {k}: PSNR={v.get('psnr',0):.2f}, RSE={v.get('rse_mean',0):.6f}")
    if 'centering_sharpening_ablation' in results:
        print(f"\n{'='*80}\n  CENTERING+SHARPENING\n{'='*80}")
        for l, v in results['centering_sharpening_ablation'].items():
            print(f"  {l}: PSNR={v.get('psnr',0):.2f}, RSE={v.get('rse_mean',0):.6f}")
    print(f"\n{'='*80}\n  Done.\n{'='*80}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', type=str, default='outputs/results')
    main(p.parse_args())
