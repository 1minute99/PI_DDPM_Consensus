"""
PI-DDPM UNet ported from casus/pi-ddpm (TF->PyTorch).
Matches original architecture: softplus, tiled gamma conditioning,
5 encoder/decoder levels, 32ch pre-output conv.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Softplus(nn.Module):
    def forward(self, x):
        return F.softplus(x)


class ConvBlock(nn.Module):
    """[Conv3x3 -> Softplus -> InstanceNorm] x2, matching original TF order."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            Softplus(),
            nn.InstanceNorm2d(out_ch),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            Softplus(),
            nn.InstanceNorm2d(out_ch),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """
    PI-DDPM UNet matching casus/pi-ddpm model.py UNet_ddpm.
    Input: [noisy_residual(1ch), lr_condition(1ch)] = 2ch
    Output: out_channels (2: noise_pred + gradient_pred)
    Gamma conditioning: tiled scalar -> 7x7 conv -> add to first conv.
    Activation: softplus throughout.
    Encoder: 64->128->256->512, bottleneck 512->1024
    Decoder: mirrors encoder with ConvTranspose + Conv2x2 upsampling
    Final: Conv(32,3) -> InstanceNorm -> Conv(out_ch,1,linear)
    """
    def __init__(self, in_channels=2, out_channels=2, base_channels=64,
                 channel_mults=(1, 2, 4, 8)):
        super().__init__()
        self.act = Softplus()
        channels = [base_channels * m for m in channel_mults]

        # Gamma conditioning: tile gamma spatially -> 7x7 conv
        self.gamma_conv = nn.Sequential(
            nn.Conv2d(1, channels[0], 7, padding=3),
            Softplus(),
        )

        # First encoder conv (before gamma addition)
        self.enc_first = nn.Conv2d(in_channels, channels[0], 3, padding=1)

        # Encoder blocks (after gamma add + norm)
        # Original order: Add gamma -> InstanceNorm -> Conv+softplus -> InstanceNorm
        self.enc_post_gamma = nn.Sequential(
            nn.InstanceNorm2d(channels[0]),
            nn.Conv2d(channels[0], channels[0], 3, padding=1),
            Softplus(),
            nn.InstanceNorm2d(channels[0]),
        )
        self.pools = nn.ModuleList()
        self.enc_blocks = nn.ModuleList()
        for i in range(1, len(channels)):
            self.pools.append(nn.MaxPool2d(2))
            self.enc_blocks.append(ConvBlock(channels[i - 1], channels[i]))

        # Bottleneck: pool -> conv(ch[-1]) -> conv(ch[-1]*2)
        self.pool_bottom = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(channels[-1], channels[-1], 3, padding=1),
            Softplus(),
            nn.InstanceNorm2d(channels[-1]),
            nn.Conv2d(channels[-1], channels[-1] * 2, 3, padding=1),
            Softplus(),
            nn.InstanceNorm2d(channels[-1] * 2),
        )

        # Decoder: ConvTranspose(stride=2) -> Conv2d(2x2) -> cat skip -> ConvBlock
        self.up_convt = nn.ModuleList()
        self.up_conv2 = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        ch_in = channels[-1] * 2
        for ch_out in reversed(channels):
            self.up_convt.append(nn.ConvTranspose2d(ch_in, ch_out, 3, stride=2, padding=1, output_padding=1))
            self.up_conv2.append(nn.Sequential(nn.Conv2d(ch_out, ch_out, 2, padding=0), Softplus()))
            self.dec_blocks.append(ConvBlock(ch_out * 2, ch_out))
            ch_in = ch_out

        # Final output: conv(32,3) -> softplus -> norm -> conv(out,1,linear)
        self.final = nn.Sequential(
            nn.Conv2d(channels[0], 32, 3, padding=1),
            Softplus(),
            nn.InstanceNorm2d(32),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, x, gamma):
        """
        Args:
            x: (B, 2, H, W) concat of [noisy_residual, lr_condition]
            gamma: (B,) or (B,1) cumulative alpha values
        """
        if gamma.dim() == 1:
            gamma = gamma.unsqueeze(1)
        B, _, H, W = x.shape

        # Tile gamma to spatial dims: (B,1) -> (B,1,H,W)
        gamma_tiled = gamma.view(B, 1, 1, 1).expand(B, 1, H, W)
        gamma_feat = self.gamma_conv(gamma_tiled)

        # First encoder conv + gamma conditioning
        h = self.act(self.enc_first(x))
        h = h + gamma_feat
        h = self.enc_post_gamma(h)

        # Encoder
        skips = [h]
        for pool, enc in zip(self.pools, self.enc_blocks):
            h = pool(h)
            h = enc(h)
            skips.append(h)

        # Bottleneck
        h = self.pool_bottom(h)
        h = self.bottleneck(h)

        # Decoder
        for up_t, up_c, dec, skip in zip(
                self.up_convt, self.up_conv2, self.dec_blocks, reversed(skips)):
            h = self.act(up_t(h))
            # Pad to match skip size after 2x2 conv reduces spatial by 1
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            # 2x2 conv (may reduce spatial dims by 1, so pad first)
            h_padded = F.pad(h, (0, 1, 0, 1), mode='reflect')
            h = up_c(h_padded)
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            h = torch.cat([skip, h], dim=1)
            h = dec(h)

        return self.final(h)
