"""
Gaussian Diffusion for PI-DDPM.
Ported from casus/pi-ddpm. Key design choices matching original:
- Residual learning: diffusion operates on (HR - LR) residual
- Physics gradient uses y_t = x_t + sqrt(gamma)*x_lr
- Forward model applied at half resolution (rescale)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class GaussianDiffusion(nn.Module):
    def __init__(self, model, timesteps=1000, beta_schedule='linear',
                 beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.model = model
        self.timesteps = timesteps

        # Schedule: alpha_vec = 1 - linspace(beta_start, beta_end, T)
        # gamma_vec = cumprod(alpha_vec)
        if beta_schedule == 'linear':
            alpha_vec = 1.0 - np.linspace(beta_start, beta_end, timesteps)
            gamma_vec = np.cumprod(alpha_vec)
        elif beta_schedule == 'cosine':
            t = np.arange(timesteps)
            s = 0.008
            gamma_vec = np.cos(((t / t[-1] + s) / (1 + s)) * np.pi / 2) ** 2
            gamma_vec /= gamma_vec[0]
            alpha_vec = np.zeros_like(gamma_vec)
            alpha_vec[0] = gamma_vec[0]
            for i in range(1, len(alpha_vec)):
                alpha_vec[i] = gamma_vec[i] / gamma_vec[i - 1]
            beta_vec = np.clip(1 - alpha_vec, 0, 0.999)
            alpha_vec = 1 - beta_vec
            gamma_vec = np.cumprod(alpha_vec)
        else:
            raise ValueError(f"Unknown schedule: {beta_schedule}")

        self.register_buffer('alpha_vec', torch.tensor(alpha_vec, dtype=torch.float32))
        self.register_buffer('gamma_vec', torch.tensor(gamma_vec, dtype=torch.float32))

    def q_sample(self, x_0, gamma):
        """Forward process: x_t = sqrt(gamma)*x_0 + sqrt(1-gamma)*noise"""
        noise = torch.randn_like(x_0)
        gamma_v = gamma.view(-1, 1, 1, 1)
        x_t = torch.sqrt(gamma_v) * x_0 + torch.sqrt(1 - gamma_v) * noise
        return x_t, noise

    def training_losses(self, x_hr, x_lr, forward_model=None):
        """
        PI-DDPM training loss matching original.
        Operates in RESIDUAL space: x_0 = x_hr - x_lr.

        Args:
            x_hr: (B,1,H,W) ground truth HR in [-1,1]
            x_lr: (B,1,H,W) LR condition in [-1,1]
            forward_model: ForwardModel for physics gradient
        Returns:
            dict with 'loss', 'noise_loss', 'grad_loss'
        """
        B = x_hr.shape[0]

        # Residual: what the diffusion models
        x_0 = x_hr - x_lr

        # Sample gamma (continuous, matching original sample_gamma)
        t_idx = torch.randint(1, self.timesteps, (B,), device=x_hr.device)
        gamma_tm = self.gamma_vec[t_idx - 1]
        gamma_t = self.gamma_vec[t_idx]
        # Uniform between consecutive gammas
        u = torch.rand(B, device=x_hr.device)
        gamma = gamma_tm + u * (gamma_t - gamma_tm)

        # Forward process on residual
        x_t, noise = self.q_sample(x_0, gamma)

        # Model input: concat(x_t, x_lr)
        model_input = torch.cat([x_t, x_lr], dim=1)
        pred = self.model(model_input, gamma)
        pred_noise = pred[:, 0:1]
        pred_grad = pred[:, 1:2]

        # Noise loss: ||noise - pred_noise||^2
        noise_loss = F.mse_loss(pred_noise, noise)

        # Gradient loss (physics-informed)
        grad_loss = torch.tensor(0.0, device=x_hr.device)
        if forward_model is not None:
            gamma_v = gamma.view(-1, 1, 1, 1)
            # Force FP32 for FFT-based gradient computation (unstable in FP16)
            with torch.enable_grad(), torch.amp.autocast('cuda', enabled=False):
                x_lr_f = x_lr.float()
                x_t_f = x_t.float()
                gamma_v_f = gamma_v.float()

                # y_t = x_t + sqrt(gamma) * x_lr (SR estimate at step t)
                x_t_grad = x_t_f.detach().requires_grad_(True)
                y_t = x_t_grad + torch.sqrt(gamma_v_f) * x_lr_f

                # Rescale to half resolution and normalize to [0,1]
                H, W = y_t.shape[-2:]
                y_half = F.interpolate(y_t, size=(H // 2, W // 2),
                                       mode='bilinear', align_corners=False)
                y_half_01 = y_half * 0.5 + 0.5  # [-1,1] -> [0,1]

                # Forward model (PSF convolution at half res)
                pred_degraded = forward_model.degrade(y_half_01)

                # Resize back to full res + per-sample norm_01 to [-1,1]
                # (matches original: norm_01(resize(pred_dirty)) * 2 - 1)
                pred_full = F.interpolate(pred_degraded, size=(H, W),
                                          mode='bilinear', align_corners=False)
                pmin = pred_full.amin(dim=(1, 2, 3), keepdim=True).detach()
                pmax = pred_full.amax(dim=(1, 2, 3), keepdim=True).detach()
                pred_norm = (pred_full - pmin) / (pmax - pmin + 1e-8) * 2 - 1

                # Compare with LR condition in [-1,1] at full res
                # Note: original uses a separate clean LR (noiseless_img);
                # with BioSR real WF data, x_lr serves as the reference.
                pi_l2 = torch.sum((pred_norm - x_lr_f) ** 2,
                                  dim=(1, 2, 3), keepdim=True)
                target_grad = torch.autograd.grad(
                    pi_l2.sum(), x_t_grad, create_graph=False)[0]

            grad_loss = F.mse_loss(pred_grad.float(),
                                   target_grad.detach())

        total_loss = noise_loss + 0.001 * grad_loss

        return {
            'loss': total_loss,
            'noise_loss': noise_loss,
            'grad_loss': grad_loss,
        }

    @torch.no_grad()
    def ddpm_sample(self, x_lr, timesteps_test=None,
                    smooth_factor=0.01, nu_lr=0.01, reg_type='l1'):
        """
        DDPM reverse sampling with physics guidance.
        Uses the TRAINED noise schedule (not a hardcoded linear one).
        Returns SR image (residual + LR).
        """
        if timesteps_test is None:
            timesteps_test = self.timesteps
        B, C, H, W = x_lr.shape
        device = x_lr.device

        # Use the trained schedule (Bug fix: was hardcoded linear)
        alpha_vec = self.alpha_vec.cpu().numpy()
        gamma_vec = self.gamma_vec.cpu().numpy()

        pred_sr = torch.randn(B, 1, H, W, device=device)

        for t in range(timesteps_test, 0, -1):
            z = torch.randn_like(pred_sr) if t > 1 else torch.zeros_like(pred_sr)
            idx = t - 1
            alpha_t = float(alpha_vec[idx])
            gamma_t = float(gamma_vec[idx])
            gamma_tm1 = float(gamma_vec[idx - 1]) if idx >= 1 else 1.0
            # Clip beta to prevent 1/sqrt(alpha) blow-up with cosine schedule
            beta_t = min(1.0 - alpha_t, 0.999)

            gamma_inp = torch.full((B,), gamma_t, device=device)
            model_input = torch.cat([pred_sr, x_lr], dim=1)
            pred = self.model(model_input, gamma_inp)

            pred_noise = pred[:, 0:1]
            pred_gradient = pred[:, 1:2]

            # Gradient scaling: normalize, then scale by nu_lr * sqrt(gamma_t)
            # sqrt(gamma_t) makes guidance proportional to signal level (weak when noisy)
            grad_norm = torch.sqrt(
                (pred_gradient ** 2).sum(dim=(1, 2, 3), keepdim=True))
            pred_gradient = pred_gradient * nu_lr * math.sqrt(gamma_t) / (grad_norm + 1e-8)

            alpha_factor = beta_t / math.sqrt(1.0 - gamma_t + 1e-8)
            beta_factor = (1.0 - gamma_tm1) * beta_t / (1.0 - gamma_t + 1e-8)
            sigma = math.sqrt(max(beta_factor, 0))

            x_mean = (1.0 / math.sqrt(alpha_t)) * (pred_sr - alpha_factor * pred_noise)

            if reg_type == 'l1':
                reg = smooth_factor * torch.sign(pred_sr) * sigma
            elif reg_type == 'l2':
                reg = smooth_factor * 2.0 * pred_sr * sigma
            else:
                reg = 0.0

            # Gradient correction scaled by sigma (posterior std)
            pred_sr = x_mean + sigma * z - reg - pred_gradient * sigma

        # Add back LR: SR = residual + LR
        sr = pred_sr + x_lr
        return sr

    @torch.no_grad()
    def ddim_sample(self, x_lr, ddim_steps=50, eta=0.0, nu_lr=0.01):
        """DDIM sampling with physics guidance.
        Physics gradient is applied to x_{t-1} after each DDIM step,
        scaled by noise level (sqrt(1-gamma)) to match DDPM convention.
        Returns SR = residual + LR."""
        B, C, H, W = x_lr.shape
        device = x_lr.device

        step_size = self.timesteps // ddim_steps
        seq = list(range(0, self.timesteps, step_size))
        seq_prev = [-1] + seq[:-1]

        pred_sr = torch.randn(B, 1, H, W, device=device)

        for t_idx, t_prev_idx in zip(reversed(seq), reversed(seq_prev)):
            t = torch.full((B,), t_idx, device=device, dtype=torch.long)
            alpha_bar_t = float(self.gamma_vec[t_idx])
            alpha_bar_prev = float(self.gamma_vec[t_prev_idx]) if t_prev_idx >= 0 else 1.0

            model_input = torch.cat([pred_sr, x_lr], dim=1)
            pred = self.model(model_input, self.gamma_vec[t])
            pred_noise = pred[:, 0:1]
            pred_gradient = pred[:, 1:2]

            # x_0 prediction
            x_0_pred = (pred_sr - math.sqrt(1.0 - alpha_bar_t) * pred_noise) / (
                math.sqrt(alpha_bar_t) + 1e-8)
            x_0_pred = x_0_pred.clamp(-3, 3)

            sigma = eta * math.sqrt(
                (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t + 1e-8)) * math.sqrt(
                max(1.0 - alpha_bar_t / (alpha_bar_prev + 1e-8), 0))

            dir_xt = math.sqrt(max(1.0 - alpha_bar_prev - sigma ** 2, 0)) * pred_noise
            noise = sigma * torch.randn_like(pred_sr) if eta > 0 else 0

            pred_sr = math.sqrt(alpha_bar_prev) * x_0_pred + dir_xt + noise

            # Physics gradient correction on x_{t-1}
            # Normalize, scale by nu_lr * sqrt(gamma_t), then by noise level sqrt(1-gamma_prev)
            # This matches DDPM: guidance is weak when noisy, vanishes as we approach clean
            if nu_lr > 0:
                grad_norm = torch.sqrt(
                    (pred_gradient ** 2).sum(dim=(1, 2, 3), keepdim=True))
                noise_scale = math.sqrt(max(1.0 - alpha_bar_prev, 0))
                grad_correction = pred_gradient * nu_lr * math.sqrt(alpha_bar_t) / (grad_norm + 1e-8)
                pred_sr = pred_sr - grad_correction * noise_scale

        # Add back LR: SR = residual + LR
        sr = pred_sr + x_lr
        return sr

    def inference(self, x_lr, use_ddim=True, ddim_steps=50, eta=0.0,
                  smooth_factor=0.01, nu_lr=0.01, reg_type='l1'):
        """Unified inference. Returns SR in [-1,1]."""
        if use_ddim:
            return self.ddim_sample(x_lr, ddim_steps, eta, nu_lr=nu_lr)
        else:
            return self.ddpm_sample(x_lr, smooth_factor=smooth_factor,
                                    nu_lr=nu_lr, reg_type=reg_type)

    def _extract(self, arr, t, shape):
        B = t.shape[0]
        out = arr.gather(0, t)
        return out.reshape(B, *((1,) * (len(shape) - 1)))
