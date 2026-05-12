import torch
import torch.nn as nn
import torch.nn.functional as F

from lvdm.models.utils_diffusion import timestep_embedding


def _group_norm(num_channels):
    num_groups = min(32, num_channels)
    while num_channels % num_groups != 0 and num_groups > 1:
        num_groups -= 1
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_channels)


class TimeConditionedResBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels, time_embed_dim):
        super().__init__()
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_embed_dim, out_channels)
        self.norm2 = _group_norm(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, temb):
        residual = self.skip(x)
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(temb))[:, :, None, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + residual


class PhysicalLatentClassifier(nn.Module):
    """
    Predicts a physical plausibility score in [0, 1] from a noisy latent x_t and a
    clean-latent estimate. During training, `latent` should be the encoded clean
    latent z; during inference, `latent` can be the current pred_x0 estimate.
    """

    def __init__(
        self,
        latent_channels=4,
        hidden_channels=128,
        time_embed_dim=512,
        channel_multipliers=(1, 2, 4),
        use_latent_pair=True,
        dropout=0.0,
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.use_latent_pair = use_latent_pair
        in_channels = latent_channels * 2 if use_latent_pair else latent_channels

        self.time_embed = nn.Sequential(
            nn.Linear(hidden_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        self.input_proj = nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1)

        blocks = []
        downsamples = []
        current_channels = hidden_channels
        for level, mult in enumerate(channel_multipliers):
            out_channels = hidden_channels * mult
            blocks.append(
                TimeConditionedResBlock3D(
                    current_channels, out_channels, time_embed_dim
                )
            )
            blocks.append(
                TimeConditionedResBlock3D(out_channels, out_channels, time_embed_dim)
            )
            current_channels = out_channels
            if level != len(channel_multipliers) - 1:
                downsamples.append(
                    nn.Conv3d(
                        current_channels,
                        current_channels,
                        kernel_size=3,
                        stride=(1, 2, 2),
                        padding=1,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.downsamples = nn.ModuleList(downsamples)
        self.mid = TimeConditionedResBlock3D(
            current_channels, current_channels, time_embed_dim
        )
        self.out_norm = _group_norm(current_channels)
        self.out_pool = nn.AdaptiveAvgPool3d(1)
        self.out_dropout = nn.Dropout(dropout)
        self.out_head = nn.Sequential(
            nn.Linear(current_channels + time_embed_dim, current_channels),
            nn.SiLU(),
            nn.Linear(current_channels, 1),
        )

    def forward(self, noisy_latent, timesteps, latent=None):
        if self.use_latent_pair:
            if latent is None:
                latent = torch.zeros_like(noisy_latent)
            x = torch.cat([latent, noisy_latent], dim=1)
        else:
            x = noisy_latent

        temb = timestep_embedding(
            timesteps, self.input_proj.out_channels, repeat_only=False
        )
        temb = self.time_embed(temb.to(noisy_latent.dtype))

        h = self.input_proj(x)
        downsample_idx = 0
        for block_idx, block in enumerate(self.blocks):
            h = block(h, temb)
            if block_idx % 2 == 1 and downsample_idx < len(self.downsamples):
                h = self.downsamples[downsample_idx](h)
                downsample_idx += 1

        h = self.mid(h, temb)
        h = F.silu(self.out_norm(h))
        h = self.out_pool(h).flatten(1)
        h = self.out_dropout(h)
        h = torch.cat([h, temb], dim=1)
        return torch.sigmoid(self.out_head(h)).squeeze(-1)
