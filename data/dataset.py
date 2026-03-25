"""BioSR Dataset loader."""
import torch
import random
import os
from torch.utils.data import Dataset
import tifffile
from pathlib import Path


def _filter_valid_pairs(wf_files, gt_files):
    """Filter out empty (0-byte) files and keep only matched pairs."""
    wf_dict = {f.stem: f for f in wf_files}
    gt_dict = {f.stem: f for f in gt_files}
    common = sorted(set(wf_dict.keys()) & set(gt_dict.keys()))
    valid_wf, valid_gt = [], []
    for stem in common:
        wf_path, gt_path = wf_dict[stem], gt_dict[stem]
        if os.path.getsize(wf_path) > 0 and os.path.getsize(gt_path) > 0:
            valid_wf.append(wf_path)
            valid_gt.append(gt_path)
    return valid_wf, valid_gt


class BioSRDataset(Dataset):
    def __init__(self, data_dir, split='train', snr_level=None, transform=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        if split == 'train':
            wf_dir = self.data_dir / 'training_wf'
            gt_dir = self.data_dir / 'training_gt'
        elif split == 'validate':
            wf_dir = self.data_dir / 'validate_wf'
            gt_dir = self.data_dir / 'validate_gt'
        elif split == 'test':
            gt_dir = self.data_dir / 'test_gt'
            if snr_level is not None:
                wf_dir = self.data_dir / 'test_wf' / f'level_{snr_level:02d}'
            else:
                wf_dir = self.data_dir / 'test_wf' / 'level_05'
        else:
            raise ValueError(f"Unknown split: {split}")

        wf_files = sorted(wf_dir.glob('*.tif'))
        gt_files = sorted(gt_dir.glob('*.tif'))
        self.wf_files, self.gt_files = _filter_valid_pairs(wf_files, gt_files)
        assert len(self.wf_files) > 0, f"No valid pairs in {wf_dir}"
        assert len(self.wf_files) == len(self.gt_files)

    def __len__(self):
        return len(self.wf_files)

    def __getitem__(self, idx):
        wf = tifffile.imread(str(self.wf_files[idx])).astype('float32').squeeze()
        gt = tifffile.imread(str(self.gt_files[idx])).astype('float32').squeeze()
        # Independent per-image normalization for full dynamic range
        wf = (wf - wf.min()) / (wf.max() - wf.min() + 1e-8)
        gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-8)
        wf = torch.from_numpy(wf).unsqueeze(0)  # (1, H, W)
        gt = torch.from_numpy(gt).unsqueeze(0)  # (1, H, W)
        if self.transform:
            # Random horizontal flip
            if random.random() > 0.5:
                wf, gt = wf.flip(-1), gt.flip(-1)
            # Random vertical flip
            if random.random() > 0.5:
                wf, gt = wf.flip(-2), gt.flip(-2)
            # Random 90-degree rotation
            k = random.randint(0, 3)
            wf, gt = wf.rot90(k, [-2, -1]), gt.rot90(k, [-2, -1])
        return wf, gt
