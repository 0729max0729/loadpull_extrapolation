# transformer_denoiser.py
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# helpers
# -------------------------
def timestep_embedding(t, dim: int):
    """
    sinusoidal time embedding: t: (B,) float or long -> (B, dim)
    """
    if t.dtype != torch.float32 and t.dtype != torch.float64:
        t = t.float()
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(10000.0) / (half - 1))
    )
    args = t[:, None] * freqs[None, :]
    args = args.squeeze(1)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0,1))
    return emb  # (B,dim)


def patchify(x, p):
    """
    x: (B,C,H,W) -> (B, L, C*p*p) where L=(H/p)*(W/p)
    """
    B, C, H, W = x.shape
    assert H % p == 0 and W % p == 0
    x = x.reshape(B, C, H//p, p, W//p, p)
    x = x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H//p)*(W//p), p*p*C)
    return x


def unpatchify(tokens, p, H, W, C):
    """
    tokens: (B, L, C*p*p) -> (B,C,H,W), L=(H/p)*(W/p)
    """
    B, L, PP = tokens.shape
    assert PP == C * p * p
    h = H // p
    w = W // p
    x = tokens.reshape(B, h, w, p, p, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, H, W)
    return x


# -------------------------
# Transformer blocks
# -------------------------
class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop(x)
        x = self.fc2(x); x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.drop1 = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = MLP(dim, mlp_ratio, drop)

        # FiLM（每層的 scale / shift 由條件產生）
        self.film_scale = nn.Linear(dim, dim)
        self.film_shift = nn.Linear(dim, dim)

    def forward(self, x, cond_vec):
        """
        x: (B, L, D)
        cond_vec: (B, D) -> broadcast 成 (B,L,D) 做 FiLM
        """
        # attention
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(h)

        # FiLM 前的 LN + MLP
        h = self.norm2(x)
        h = self.mlp(h)

        # FiLM
        s = self.film_scale(cond_vec).unsqueeze(1)  # (B,1,D)
        b = self.film_shift(cond_vec).unsqueeze(1)  # (B,1,D)
        h = h * (1 + s) + b

        x = x + h
        return x


# -------------------------
# Diffusion Transformer Denoiser
# -------------------------
class DiffTransformerConfig:
    def __init__(
        self,
        in_ch=3,            # x_t
        ctx_ch=3,           # context (known region, others 0)
        qmap_ch=6,          # qmap (mask_unknown, x,y,rho,theta,ratio)
        out_ch=3,           # predict epsilon (same channels as image)
        patch=16,           # ViT patch size
        dim=768,            # token dim
        depth=12,           # layers
        heads=8,            # attn heads
        mlp_ratio=4.0,
        drop=0.0,
        t_dim=256           # time embedding dim
    ):
        self.in_ch   = in_ch
        self.ctx_ch  = ctx_ch
        self.qmap_ch = qmap_ch
        self.out_ch  = out_ch
        self.patch   = patch
        self.dim     = dim
        self.depth   = depth
        self.heads   = heads
        self.mlp_ratio = mlp_ratio
        self.drop    = drop
        self.t_dim   = t_dim


# uvit_diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------- UViT Block ----------
class UViTBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        # x: (B, L, D)
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x

# ---------- Overlap Patch Embed ----------
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_ch, dim, patch=8):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch//2, padding=patch//4)
    def forward(self, x):
        feat = self.conv(x)
        B, C, H, W = feat.shape
        tokens = rearrange(feat, "b c h w -> b (h w) c")
        return tokens, (H, W)

# ---------- UViT-based Diffusion Model ----------
class UViTDiffusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.in_total = cfg.in_ch + cfg.ctx_ch + cfg.qmap_ch
        self.embed = OverlapPatchEmbed(self.in_total, cfg.dim, patch=cfg.patch)
        self.pos = nn.Parameter(torch.randn(1, 10000, cfg.dim) * 0.02)

        # cond embed
        self.t_embed = nn.Sequential(
            nn.Linear(cfg.t_dim, cfg.dim),
            nn.SiLU(),
            nn.Linear(cfg.dim, cfg.dim)
        )

        self.gc_embed = nn.Sequential(
            nn.Linear(cfg.ctx_ch + cfg.qmap_ch, cfg.dim),
            nn.GELU(),
            nn.Linear(cfg.dim, cfg.dim)
        )

        # transformer backbone
        self.blocks = nn.ModuleList([
            UViTBlock(cfg.dim, cfg.heads, cfg.mlp_ratio, cfg.drop)
            for _ in range(cfg.depth)
        ])

        self.norm = nn.LayerNorm(cfg.dim)
        self.proj_out = nn.Linear(cfg.dim, cfg.out_ch)

        # refinement head (anti-blocky)
        self.refine = nn.Sequential(
            nn.Conv2d(cfg.out_ch + cfg.in_ch + cfg.ctx_ch, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, cfg.out_ch, 3, padding=1)
        )

    def forward(self, x_t, t, ctx, qmap):
        B, _, H, W = x_t.shape

        # 1) 拼上下文，做 overlap patch embed
        inp = torch.cat([x_t, ctx, qmap], dim=1)  # (B, in_total, H, W)
        tokens, (h_p, w_p) = self.embed(inp)  # tokens: (B, L, D), L=h_p*w_p

        L = tokens.size(1)
        tokens = tokens + self.pos[:, :L, :]

        # 2) 時間 + 全域條件
        t_emb = self.t_embed(timestep_embedding(t, self.cfg.t_dim))  # (B, D)
        ctx_g = F.adaptive_avg_pool2d(ctx, 1).flatten(1)  # (B, ctx_ch)
        qmap_g = F.adaptive_avg_pool2d(qmap, 1).flatten(1)  # (B, qmap_ch)
        g_vec = self.gc_embed(torch.cat([ctx_g, qmap_g], dim=1))  # (B, D)
        cond_vec = (t_emb + g_vec).unsqueeze(1)  # (B, 1, D)

        # 3) Transformer
        h = tokens + cond_vec
        for blk in self.blocks:
            h = blk(h)

        h = self.norm(h)
        eps_patch = self.proj_out(h)  # (B, L, out_ch)
        eps_low = rearrange(eps_patch, "b (hp wp) c -> b c hp wp", hp=h_p, wp=w_p)  # (B, out_ch, h_p, w_p)

        # 4) ★ 上採樣回原圖大小，避免與 x_t/ctx 尺寸不一致
        eps_img = F.interpolate(eps_low, size=(H, W), mode="bilinear", align_corners=False)  # (B, out_ch, H, W)

        # 5) 精修 head：用 x_t/ctx 當 skip，抹平貼片邊界
        ref_in = torch.cat([eps_img, x_t, ctx], dim=1)  # (B, out_ch+in_ch+ctx_ch, H, W)
        refine_delta = self.refine(ref_in)
        eps_img = eps_img + refine_delta

        # 6) 輕量平滑（可留可去）
        eps_img = (eps_img + F.avg_pool2d(eps_img, kernel_size=3, stride=1, padding=1)) / 2

        return eps_img
