import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_channels, out_channels, stride):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(0.2),
    )


class Encoder(nn.Module):
    def __init__(self, image_size, channels, latent_dim):
        super().__init__()
        layers, previous = [], 3
        for width in channels:
            layers.append(conv_block(previous, width, stride=2))
            previous = width
        self.features = nn.Sequential(*layers, nn.Flatten())
        self.final_size = image_size // 2 ** len(channels)
        flat = channels[-1] * self.final_size ** 2
        self.mu_head = nn.Linear(flat, latent_dim)
        self.logvar_head = nn.Linear(flat, latent_dim)

    def forward(self, x):
        h = self.features(x)
        return self.mu_head(h), self.logvar_head(h)


class Decoder(nn.Module):
    """Mirror of the encoder. Upsampling then a 3x3 convolution avoids checkerboard artifacts."""

    def __init__(self, image_size, channels, latent_dim):
        super().__init__()
        reversed_channels = list(reversed(channels))
        self.start_channels = reversed_channels[0]
        self.start_size = image_size // 2 ** len(channels)
        self.expand = nn.Linear(latent_dim, self.start_channels * self.start_size ** 2)
        layers = []
        widths = reversed_channels[1:] + [reversed_channels[-1]]
        previous = self.start_channels
        for width in widths:
            layers += [nn.Upsample(scale_factor=2, mode="nearest"), conv_block(previous, width, stride=1)]
            previous = width
        self.features = nn.Sequential(*layers)
        # The output layer is a plain convolution: no normalization, activation or dropout before the sigmoid.
        self.to_rgb = nn.Conv2d(previous, 3, kernel_size=3, padding=1)

    def forward(self, z):
        h = self.expand(z).view(-1, self.start_channels, self.start_size, self.start_size)
        return torch.sigmoid(self.to_rgb(self.features(h)))


class VariationalAutoencoder(nn.Module):
    def __init__(self, image_size=128, channels=(32, 64, 128, 256, 512), latent_dim=128):
        super().__init__()
        if image_size % 2 ** len(channels):
            raise ValueError("image_size must be divisible by 2 ** len(channels)")
        self.latent_dim = latent_dim
        self.encoder = Encoder(image_size, channels, latent_dim)
        self.decoder = Decoder(image_size, channels, latent_dim)

    @staticmethod
    def reparameterize(mu, log_var, generator=None):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn(std.shape, device=std.device, dtype=std.dtype, generator=generator)
        return mu + std * eps

    def forward(self, x, generator=None):
        mu, log_var = self.encoder(x)
        log_var = log_var.clamp(-30.0, 20.0)  # keeps exp() finite under mixed precision
        z = self.reparameterize(mu, log_var, generator)
        return self.decoder(z), mu, log_var

    @torch.no_grad()
    def sample(self, count, device, generator=None):
        z = torch.randn(count, self.latent_dim, device=device, generator=generator)
        return self.decoder(z)


def vae_loss(reconstructed, target, mu, log_var, kl_weight=1.0):
    """Per-image loss: summed squared pixel error plus KL divergence to N(0, I), averaged over the batch."""
    reconstructed, target, mu, log_var = (t.float() for t in (reconstructed, target, mu, log_var))
    recon = F.mse_loss(reconstructed, target, reduction="none").flatten(1).sum(dim=1).mean()
    kl = (-0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).sum(dim=1)).mean()
    return recon + kl_weight * kl, recon, kl
