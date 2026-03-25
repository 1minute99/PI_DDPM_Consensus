"""Generate paper figures from ablation results."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import argparse, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

MODES = ["baseline","mean","hard_mask","risk_weighted",
         "spatial_blur","freq_selective","ema_reweighted"]

def load_results(d):
    with open(Path(d)/'ablation'/'ablation_results.json') as f:
        return json.load(f)

def get_avg(res):
    sks = sorted(k for k in res if k.startswith('snr_'))
    avg = {}
    for m in MODES:
        vs = {k: [] for k in ['psnr','ssim','rse_mean','sharpness']}
        for sk in sks:
            if m in res.get(sk, {}):
                for k in vs:
                    v = res[sk][m].get(k)
                    if v is not None: vs[k].append(v)
        avg[m] = {k: np.mean(v) if v else 0 for k, v in vs.items()}
    return avg, sks

def fig2(res, od):
    avg, _ = get_avg(res)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(MODES))
    for a, met, t in zip(ax, ['psnr','rse_mean','sharpness'], ['PSNR','RSE','Sharp']):
        a.bar(x, [avg[m].get(met,0) for m in MODES], color=plt.cm.Set2(x/len(MODES)))
        a.set_xticks(x); a.set_xticklabels(MODES, rotation=45, ha='right', fontsize=6)
        a.set_title(t); a.grid(axis='y', alpha=0.3)
    plt.tight_layout(); plt.savefig(od/'fig2.png', dpi=150); plt.close()

def fig3(res, od):
    _, sks = get_avg(res)
    snrs = [int(k.split('_')[1]) for k in sks]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for m in MODES:
        a1.plot(snrs, [res[sk].get(m,{}).get('psnr',0) for sk in sks], 'o-', label=m, ms=3)
        a2.plot(snrs, [res[sk].get(m,{}).get('rse_mean',0) for sk in sks], 'o-', label=m, ms=3)
    a1.set(xlabel='SNR', ylabel='PSNR'); a1.legend(fontsize=5); a1.grid(alpha=0.3)
    a2.set(xlabel='SNR', ylabel='RSE'); a2.legend(fontsize=5); a2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(od/'fig3.png', dpi=150); plt.close()

def fig4(res, od):
    if 'k_sweep' not in res: return
    d = res['k_sweep']; ks = sorted(d, key=int)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
    a1.plot([int(k) for k in ks], [d[k].get('psnr',0) for k in ks], 'bo-')
    a1.set(xlabel='K', ylabel='PSNR'); a1.grid(alpha=0.3)
    a2.plot([int(k) for k in ks], [d[k].get('rse_mean',0) for k in ks], 'ro-')
    a2.set(xlabel='K', ylabel='RSE'); a2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(od/'fig4.png', dpi=150); plt.close()

def fig5(res, od):
    if 'strength_sweep' not in res: return
    d = res['strength_sweep']; ss = sorted(d, key=float)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
    a1.plot([float(s) for s in ss], [d[s].get('psnr',0) for s in ss], 'go-')
    a1.set(xlabel='Strength', ylabel='PSNR'); a1.grid(alpha=0.3)
    a2.plot([float(s) for s in ss], [d[s].get('rse_mean',0) for s in ss], 'mo-')
    a2.set(xlabel='Strength', ylabel='RSE'); a2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(od/'fig5.png', dpi=150); plt.close()

def fig6(res, od):
    if 'centering_sharpening_ablation' not in res: return
    d = res['centering_sharpening_ablation']; ls = list(d)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    x = np.arange(len(ls))
    for a, met, t in zip(ax, ['psnr','rse_mean','sharpness'], ['PSNR','RSE','Sharp']):
        a.bar(x, [d[l].get(met,0) for l in ls])
        a.set_xticks(x); a.set_xticklabels(ls, fontsize=5, rotation=30)
        a.set_title(t); a.grid(axis='y', alpha=0.3)
    plt.tight_layout(); plt.savefig(od/'fig6.png', dpi=150); plt.close()

def fig7(res, od):
    _, sks = get_avg(res)
    fig, ax = plt.subplots(figsize=(7, 5))
    c = plt.cm.Set1(np.linspace(0, 1, len(MODES)))
    for i, m in enumerate(MODES):
        ss = [res[sk].get(m,{}).get('ssim',0) for sk in sks]
        rs = [res[sk].get(m,{}).get('rse_mean',0) for sk in sks]
        ax.scatter(rs, ss, c=[c[i]], label=m, s=40, edgecolors='k', linewidths=0.3)
    ax.set(xlabel='RSE', ylabel='SSIM'); ax.legend(fontsize=6); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(od/'fig7.png', dpi=150); plt.close()

def fig8(res, od):
    _, sks = get_avg(res)
    d = np.array([[res.get(sk,{}).get(m,{}).get('psnr',0) for sk in sks] for m in MODES])
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(d, aspect='auto', cmap='YlOrRd')
    ax.set_yticks(range(len(MODES))); ax.set_yticklabels(MODES, fontsize=7)
    ax.set_xticks(range(len(sks))); ax.set_xticklabels([s.replace('snr_','') for s in sks])
    plt.colorbar(im)
    for i in range(len(MODES)):
        for j in range(len(sks)):
            ax.text(j, i, f'{d[i,j]:.1f}', ha='center', va='center', fontsize=5)
    plt.tight_layout(); plt.savefig(od/'fig8.png', dpi=150); plt.close()

def main(args):
    res = load_results(args.results_dir)
    od = Path(args.output_dir); od.mkdir(parents=True, exist_ok=True)
    for fn in [fig2,fig3,fig4,fig5,fig6,fig7,fig8]:
        try: fn(res, od); print(f"  {fn.__name__} OK")
        except Exception as e: print(f"  {fn.__name__} SKIP: {e}")
    print("Done.")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--results_dir', default='outputs/results')
    p.add_argument('--output_dir', default='outputs/figures/')
    main(p.parse_args())
