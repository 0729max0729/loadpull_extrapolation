# transformer_denoiser.py
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# helpers
# -------------------------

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


# uvit_diffusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ---------- Utilities ----------
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-torch.arange(half, device=t.device) * (torch.log(torch.tensor(10000.0)) / (half - 1)))
    args = t[:, None].float() * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    return emb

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
        inp = torch.cat([x_t, ctx, qmap], dim=1)
        tokens, (h_p, w_p) = self.embed(inp)
        L = tokens.size(1)
        tokens = tokens + self.pos[:, :L, :]

        # cond
        t_emb = self.t_embed(timestep_embedding(t, self.cfg.t_dim))
        ctx_g = F.adaptive_avg_pool2d(ctx, 1).flatten(1)
        qmap_g = F.adaptive_avg_pool2d(qmap, 1).flatten(1)
        g_vec = self.gc_embed(torch.cat([ctx_g, qmap_g], dim=1))
        cond_vec = (t_emb + g_vec).unsqueeze(1)

        # transformer
        h = tokens + cond_vec
        for blk in self.blocks:
            h = blk(h)

        h = self.norm(h)
        eps_patch = self.proj_out(h)                       # (B, L, out_ch)
        eps_img = rearrange(eps_patch, "b (h w) c -> b c h w", h=h_p, w=w_p)

        # refinement
        ref_in = torch.cat([eps_img, x_t, ctx], dim=1)
        eps_img = eps_img + self.refine(ref_in)
        eps_img = (eps_img + F.avg_pool2d(eps_img, 3, 1, 1)) / 2

        return eps_img
