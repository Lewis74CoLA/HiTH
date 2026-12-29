"""Independent spot-level implementation of the published dual-branch method."""
import torch
from torch import nn
from torch.nn import functional as F


def tile_features(rgb):
    """Per-tile brightness, chroma, texture and image-only chromatin proxy."""
    darkness = 1 - rgb.mean(1, keepdim=True)
    chroma = rgb.amax(1, keepdim=True) - rgb.amin(1, keepdim=True)
    nucleus_like = ((rgb[:, 2:3] > rgb[:, 1:2] + .02) & (darkness > .25)).float()
    means = F.adaptive_avg_pool2d(darkness, 4)
    texture = (F.adaptive_avg_pool2d(darkness.square(), 4) - means.square()).clamp_min(0)
    return torch.cat([means, F.adaptive_avg_pool2d(chroma, 4),
                      texture, F.adaptive_avg_pool2d(nucleus_like, 4)], dim=1)


class SpotModel(nn.Module):
    def __init__(self, proteins):
        super().__init__()
        self.morphology = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.density = nn.Sequential(nn.Linear(1, 16), nn.GELU())
        self.merge = nn.Linear(80, 128)
        self.graph1, self.graph2 = nn.Linear(4, 64), nn.Linear(64, 128)
        self.attention = nn.Linear(128, 1)
        self.protein = nn.Sequential(nn.LayerNorm(128), nn.Dropout(.2), nn.Linear(128, proteins))
        self.organization = nn.Linear(128, 2)
        xy = torch.cartesian_prod(torch.arange(4), torch.arange(4)).float()
        adjacency = (torch.cdist(xy, xy, p=1) <= 1).float()
        degree = adjacency.sum(1).rsqrt()
        self.register_buffer("adj", degree[:, None]*adjacency*degree[None, :])

    def forward(self, rgb):
        features = tile_features(rgb)
        proxy = features[:, 3].mean((1, 2))[:, None]
        morphology = self.merge(torch.cat([self.morphology(2*rgb-1), self.density(torch.log1p(proxy))], dim=-1))
        nodes = features.flatten(2).transpose(1, 2)
        graph = self.graph2(self.adj @ F.gelu(self.graph1(self.adj @ nodes))).mean(1)
        pair = torch.stack([morphology, graph], dim=1)
        fused = (pair * self.attention(pair).softmax(dim=1)).sum(1)
        return self.protein(fused), self.organization(fused)


def organization_proxy(rgb):
    """Image-derived pseudo-label for tile-level chromatin proxy heterogeneity."""
    proxy = tile_features(rgb)[:, 3]
    horizontal = (proxy[:, :, 1:] - proxy[:, :, :-1]).abs().mean((1, 2))
    vertical = (proxy[:, 1:, :] - proxy[:, :-1, :]).abs().mean((1, 2))
    return (horizontal + vertical) / 2
