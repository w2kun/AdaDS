"""Trainable networks of AdaDS: the calibration network R and the noise sampler S."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import LayerNorm2d
from timm.models.convnext import ConvNeXtBlock
from timm.models.vision_transformer import VisionTransformer


def _blocks(dim, n):
    return nn.Sequential(*[ConvNeXtBlock(dim) for _ in range(n)])


def _down(c_in, c_out):
    return nn.Sequential(LayerNorm2d(c_in), nn.Conv2d(c_in, c_out, 2, 2))


def _up(c_in, c_out):
    return nn.Sequential(LayerNorm2d(c_in), nn.ConvTranspose2d(c_in, c_out, 2, 2))


# ---------------------------------------------------------------------------
# Image branch: Depth Anything V2 (ViT-S) with patch size 16 and depth injection
# ---------------------------------------------------------------------------
class DINOv2(VisionTransformer):
    """timm ViT that resamples positional embeddings exactly as the original DINOv2 code."""

    def _pos_embed(self, x):
        B, H, W, C = x.shape
        M = int((self.pos_embed.shape[1] - 1) ** 0.5)
        patch_pos = F.interpolate(
            self.pos_embed[:, 1:].reshape(1, M, M, C).permute(0, 3, 1, 2),
            scale_factor=((H + 0.1) / M, (W + 0.1) / M), mode="bicubic",
        )
        pos = torch.cat([self.pos_embed[:, :1], patch_pos.flatten(2).transpose(1, 2)], 1)
        return torch.cat([self.cls_token.expand(B, -1, -1), x.reshape(B, -1, C)], 1) + pos


class ResidualConvUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, 1, 1)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class FusionBlock(nn.Module):
    """DPT feature fusion block; the depth feature `res` is added before upsampling."""

    def __init__(self, c, has_skip=True):
        super().__init__()
        self.resConfUnit1 = ResidualConvUnit(c) if has_skip else None
        self.resConfUnit2 = ResidualConvUnit(c)
        self.out_conv = nn.Conv2d(c, c, 1)

    def forward(self, x, skip=None, res=None, size=None):
        if skip is not None:
            x = x + self.resConfUnit1(skip)
        x = self.resConfUnit2(x) + res
        kw = {"size": size} if size is not None else {"scale_factor": 2}
        return self.out_conv(F.interpolate(x, **kw, mode="bilinear", align_corners=True))


class DPTHead(nn.Module):
    def __init__(self, embed_dim=384, features=64, out_channels=(48, 96, 192, 384)):
        super().__init__()
        self.projects = nn.ModuleList([nn.Conv2d(embed_dim, c, 1) for c in out_channels])
        c = out_channels
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(c[0], c[0], 4, 4), nn.ConvTranspose2d(c[1], c[1], 2, 2),
            nn.Identity(), nn.Conv2d(c[3], c[3], 3, 2, 1),
        ])
        self.scratch = nn.Module()
        for i, ci in enumerate(out_channels, 1):
            setattr(self.scratch, f"layer{i}_rn", nn.Conv2d(ci, features, 3, 1, 1, bias=False))
            setattr(self.scratch, f"refinenet{i}", FusionBlock(features, has_skip=i != 4))
        self.scratch.output_conv1 = nn.Conv2d(features, features // 2, 3, 1, 1)

    def forward(self, feats, res):
        s = self.scratch
        l1, l2, l3, l4 = [rs(p(x)) for x, p, rs in zip(feats, self.projects, self.resize_layers)]
        l1, l2, l3, l4 = s.layer1_rn(l1), s.layer2_rn(l2), s.layer3_rn(l3), s.layer4_rn(l4)
        p4 = s.refinenet4(l4, res=res[3], size=l3.shape[2:])         # 1/16
        p3 = s.refinenet3(p4, l3, res=res[2], size=l2.shape[2:])     # 1/8
        p2 = s.refinenet2(p3, l2, res=res[1], size=l1.shape[2:])     # 1/4
        p1 = s.output_conv1(s.refinenet1(p2, l1, res=res[0]))        # 1/2
        return p3, p2, p1


class DepthAnythingV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.pretrained = DINOv2(img_size=592, patch_size=16, embed_dim=384, depth=12, num_heads=6,
                                 init_values=1.0, num_classes=0, dynamic_img_size=True)
        self.depth_head = DPTHead()

    def forward(self, x, res):
        feats = self.pretrained.forward_intermediates(x, indices=[2, 5, 8, 11], norm=True, intermediates_only=True)
        return self.depth_head(feats, res)


# ---------------------------------------------------------------------------
# Calibration stage
# ---------------------------------------------------------------------------
class LatentBranch(nn.Module):
    """UNet-like depth branch operating on the 1/8 depth latent."""

    def __init__(self, in_dim=4, dims=(48, 96, 192, 384), n_blocks=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_dim, dims[1], 3, 1, 1), LayerNorm2d(dims[1]))
        self.block0, self.down0 = _blocks(dims[1], n_blocks), _down(dims[1], dims[2])
        self.block1, self.down1 = _blocks(dims[2], n_blocks), _down(dims[2], dims[3])
        self.block2 = _blocks(dims[3], n_blocks)
        self.up2, self.up1, self.up0 = _up(dims[3], dims[2]), _up(dims[2], dims[1]), _up(dims[1], dims[0])

    def forward(self, x):
        x1 = self.block0(self.stem(x))   # 1/8
        x2 = self.block1(self.down0(x1))  # 1/16
        x3 = self.block2(self.down1(x2))  # 1/32
        x2 = self.up2(x3) + x2
        x1 = self.up1(x2) + x1
        return self.up0(x1), x1, x2, x3   # 1/4, 1/8, 1/16, 1/32


class CalibrationNet(nn.Module):
    """R(x, d_in) -> (residual of the refined latent z_0, log sigma_0^2)."""

    def __init__(self, latent_dim=4, dims=(48, 96, 192, 384), features=64):
        super().__init__()
        self.da2 = DepthAnythingV2()
        self.dep_extractor = LatentBranch(latent_dim, dims)
        self.dep_proj2, self.dep_proj3, self.dep_proj4, self.dep_proj5 = [nn.Conv2d(c, features, 1) for c in dims]
        self.down1 = nn.Conv2d(features // 2, features, 3, 2, 1)
        self.down2 = nn.Conv2d(features, features, 3, 2, 1)
        self.dist_head = nn.Conv2d(features, latent_dim * 2, 3, 1, 1)

    def forward(self, rgb, dep_latent):
        f = self.dep_extractor(dep_latent)
        res = [p(x) for p, x in zip((self.dep_proj2, self.dep_proj3, self.dep_proj4, self.dep_proj5), f)]
        p3, p2, p1 = self.da2(rgb, res)
        p2 = self.down1(p1) + p2
        p3 = self.down2(p2) + p3
        return self.dist_head(p3).chunk(2, dim=1)


# ---------------------------------------------------------------------------
# Sampling stage
# ---------------------------------------------------------------------------
class NoiseSampler(nn.Module):
    """S(z_x, z_t, sigma_t, t) -> epsilon."""

    def __init__(self, latent_dim=4, embed_dim=1280, dims=(128, 256, 512), n_blocks=(3, 6, 3)):
        super().__init__()
        self.stem = nn.Conv2d(latent_dim * 3, dims[0], 3, 1, 1)
        self.t_proj = nn.Linear(embed_dim, dims[0], bias=False)
        self.norm = LayerNorm2d(dims[0])
        self.block0, self.down0 = _blocks(dims[0], n_blocks[0]), _down(dims[0], dims[1])
        self.block1, self.down1 = _blocks(dims[1], n_blocks[1]), _down(dims[1], dims[2])
        self.block2 = _blocks(dims[2], n_blocks[2])
        self.up2, self.up1 = _up(dims[2], dims[1]), _up(dims[1], dims[0])
        self.dev_head = nn.Conv2d(dims[0], latent_dim, 3, 1, 1)

    def forward(self, rgb_latent, mu_t, std_t, t_embed):
        x0 = self.stem(torch.cat([rgb_latent, mu_t, std_t], 1))
        x0 = self.block0(self.norm(x0 + self.t_proj(t_embed)[..., None, None]))
        x1 = self.block1(self.down0(x0))
        x2 = self.block2(self.down1(x1))
        x1 = self.up2(x2) + x1
        x0 = self.up1(x1) + x0
        return self.dev_head(x0)
