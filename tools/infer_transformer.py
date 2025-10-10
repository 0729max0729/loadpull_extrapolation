# infer_transformer.py
# -*- coding: utf-8 -*-
import os, uuid
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

from transformer_denoiser import UViTDiffusion, DiffTransformerConfig

# -----------------------
# 小工具
# -----------------------
def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_tensor(img_pil: Image.Image, size=256):
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])  # [-1,1]
    ])
    return tfm(img_pil)

def denorm(x: torch.Tensor):
    return (x*0.5 + 0.5).clamp(0,1)

def make_qmap(mask_unknown: torch.Tensor):
    """
    mask_unknown: (1,H,W) 1==unknown, 0==known
    回傳 qmap: (6,H,W)  = [mask_unknown, x, y, rho, theta, patch_ratio]
    """
    _, H, W = mask_unknown.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=mask_unknown.device),
        torch.linspace(-1, 1, W, device=mask_unknown.device),
        indexing="ij"
    )
    rho   = torch.sqrt(xx**2 + yy**2).clamp(0, 1)
    theta = torch.atan2(yy, xx) / 3.1415926535  # -1..1
    # 估個大概佔比（unknown 的比例）
    pr = mask_unknown.mean().expand_as(xx)
    qmap = torch.cat([
        mask_unknown, xx.unsqueeze(0), yy.unsqueeze(0),
        rho.unsqueeze(0), theta.unsqueeze(0), pr.unsqueeze(0)
    ], dim=0)
    return qmap  # (6,H,W)

def mask_image_center(img_t: torch.Tensor, mask_size: int = 100):
    """
    img_t: (3,H,W) in [-1,1]
    回傳 (context, mask_unknown)
      - context: 已知區（貼回原圖，其餘 0）
      - mask_unknown: (1,H,W) 1==未知、0==已知
    """
    _, H, W = img_t.shape
    half = max(4, mask_size // 2)
    cx, cy = W // 2, H // 2
    x0, x1 = max(0, cx-half), min(W, cx+half)
    y0, y1 = max(0, cy-half), min(H, cy+half)

    context = torch.zeros_like(img_t)
    context[:, y0:y1, x0:x1] = img_t[:, y0:y1, x0:x1]

    mask_unknown = torch.ones(1, H, W, device=img_t.device)
    mask_unknown[:, y0:y1, x0:x1] = 0.0
    return context, mask_unknown

# -----------------------
# 載入/建構模型
# -----------------------
def load_diff_transformer(weights_path: str,
                          device=None,
                          patch=16, dim=768, depth=12, heads=8,
                          in_ch=3, ctx_ch=3, qmap_ch=6, out_ch=3):
    if device is None:
        device = default_device()
    cfg = DiffTransformerConfig(
        in_ch=in_ch, ctx_ch=ctx_ch, qmap_ch=qmap_ch, out_ch=out_ch,
        patch=patch, dim=dim, depth=depth, heads=heads, drop=0.0, t_dim=256
    )
    net = UViTDiffusion(cfg).to(device)
    state = torch.load(weights_path, map_location=device)

    # 兼容：若是完整 checkpoint
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    net.load_state_dict(state, strict=True)
    net.train()  # 啟用 Dropout，讓 MC Dropout 生效
    return net

# === infer_transformer.py 中，取代舊版 mc_dropout_inpaint_trf ===
import math, os, uuid
import torch
import torch.nn as nn
from torchvision.utils import save_image
from PIL import Image

# 依賴: to_tensor, denorm, mask_image_center, make_qmap 已存在於同檔案

def _cosine_alpha_bar(t: torch.Tensor, s: float = 0.008) -> torch.Tensor:
    # Improved DDPM cosine schedule (Nichol & Dhariwal, 2021)
    return torch.cos(((t + s) / (1.0 + s)) * math.pi * 0.5) ** 2

def _make_alpha_bar_schedule(steps: int, device: torch.device) -> torch.Tensor:
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    ab = _cosine_alpha_bar(ts)
    ab = (ab / ab.max()).clamp(1e-6, 1.0)  # normalize, avoid 0/1 extremes
    return ab

import torch, os, uuid
from torchvision.utils import save_image

@torch.no_grad()
def mc_dropout_inpaint_trf(
    net: torch.nn.Module,
    img_pil,
    mask_size: int = 100,
    n_samples: int = 30,
    save_dir: str = "outputs2",
    steps: int = 25
):
    """
    DDIM(η=0) inpainting，可支援 n_samples 並行推論。
    - n_samples=1 時與原版完全一致。
    - n_samples>1 時會輸出 mean / std / residual。
    """
    os.makedirs(save_dir, exist_ok=True)
    device = next(net.parameters()).device


    # ---- 前處理與條件 ----
    img_t = to_tensor(img_pil).to(device)  # (3,H,W)
    context, mask_unknown = mask_image_center(img_t, mask_size=mask_size)
    qmap = make_qmap(mask_unknown)
    known = 1.0 - mask_unknown

    # ---- 建立 Cosine 累乘 ᾱ ----
    alpha_bar = _make_alpha_bar_schedule(steps, device)
    sqrt_ab   = torch.sqrt(alpha_bar)
    sqrt_omab = torch.sqrt(1.0 - alpha_bar)

    # ---- 多樣本初始化 (B,n_samples,3,H,W)
    B = n_samples
    img_t_b = img_t.unsqueeze(0).expand(B, -1, -1, -1)
    context_b = context.unsqueeze(0).expand(B, -1, -1, -1)
    known_b = known.unsqueeze(0).expand(B, -1, -1, -1)
    mask_unknown_b = mask_unknown.unsqueeze(0).expand(B, -1, -1, -1)
    qmap_b = qmap.unsqueeze(0).expand(B, -1, -1, -1)

    # 初始化雜訊
    x = torch.randn_like(img_t_b) * mask_unknown_b + context_b * known_b

    # ---- DDIM 逐步反推 ----
    for si in range(steps, 0, -1):
        t_norm = torch.full((B, 1), float(si)/float(steps), device=device)
        eps = net(x, t_norm, context_b, qmap_b)  # (B,3,H,W)
        sab_t, somab_t = sqrt_ab[si], sqrt_omab[si]
        x0_pred = (x - somab_t * eps) / (sab_t + 1e-8)
        sab_prev, somab_prev = sqrt_ab[si-1], sqrt_omab[si-1]
        x_prev = sab_prev * x0_pred + somab_prev * eps
        x = (x_prev * mask_unknown_b + context_b * known_b).clamp(-1, 1)

    # ---- 統計 mean/std ----
    inpaint_mean = x.mean(dim=0)        # (3,H,W)
    inpaint_std  = x.std(dim=0)         # (3,H,W)

    # ---- 視覺化 ----
    orig_vis   = denorm(img_t.cpu())
    masked_vis = denorm(context.cpu())
    mean_vis   = denorm(inpaint_mean.cpu())
    residual   = torch.abs(orig_vis - mean_vis)
    std_vis    = (inpaint_std / (inpaint_std.max() + 1e-8)).cpu()

    uid = uuid.uuid4().hex[:8]
    p_masked   = os.path.join(save_dir, f"masked_{uid}.png")
    p_mean     = os.path.join(save_dir, f"inpaint_{uid}.png")
    p_std      = os.path.join(save_dir, f"uncert_{uid}.png")
    p_residual = os.path.join(save_dir, f"residual_{uid}.png")

    save_image(masked_vis, p_masked)
    save_image(mean_vis,   p_mean)
    save_image(std_vis,    p_std)
    save_image(residual,   p_residual)

    return {
        "masked": p_masked,
        "mean": p_mean,
        "uncertainty": p_std,
        "residual": p_residual,
        "metrics": {
            "residual_mean": float(residual.mean().item()),
            "uncertainty_mean": float(inpaint_std.mean().item()),
        }
    }


