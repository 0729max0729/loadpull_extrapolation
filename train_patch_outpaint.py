# train_patch_outpaint.py
# -*- coding: utf-8 -*-
import os, glob, math, random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils as vutils
from PIL import Image

from transformer_denoiser import UViTDiffusion, DiffTransformerConfig

# ---------- DDPM scheduler (Cosine variant) ----------
import math
import torch

class CosineBetaScheduler:
    """
    改進版 Diffusion scheduler：使用 cosine schedule (Nichol & Dhariwal 2021)
    讓 early noise 較緩、late steps 更細緻，有助於圖像還原清晰度。
    """
    def __init__(self, timesteps=1000, s=0.008, device="cuda"):
        self.timesteps = timesteps
        self.device = torch.device(device)

        # === 建立 cosine alpha_bar(t) ===
        def alpha_bar_fn(t):
            return math.cos((t + s) / (1 + s) * math.pi / 2) ** 2

        # 累積 ᾱ_t
        alpha_bars = [alpha_bar_fn(i / timesteps) for i in range(timesteps + 1)]
        alpha_bars = torch.tensor(alpha_bars, dtype=torch.float32, device=self.device)

        # β_t = 1 - ᾱ_t / ᾱ_{t-1}
        betas = []
        for i in range(1, timesteps + 1):
            beta = 1 - (alpha_bars[i] / alpha_bars[i - 1])
            beta = min(beta, 0.999)  # 防止極端數值
            betas.append(beta)

        betas = torch.tensor(betas, dtype=torch.float32, device=self.device)
        alphas = 1.0 - betas
        alphas_cum = torch.cumprod(alphas, dim=0)

        # 常用項
        self.betas = betas
        self.alphas = alphas
        self.alphas_cum = alphas_cum
        self.sqrt_alphas_cum = torch.sqrt(alphas_cum)
        self.sqrt_one_minus_alphas_cum = torch.sqrt(1.0 - alphas_cum)

    def sample_xt(self, x0, t, noise=None):
        """
        前向擴散：x_t = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε
        """
        if noise is None:
            noise = torch.randn_like(x0)
        a = self.sqrt_alphas_cum[t][:, None, None, None]
        b = self.sqrt_one_minus_alphas_cum[t][:, None, None, None]
        return a * x0 + b * noise, noise


# ---------- Dataset ----------
class RandomPatchOutpaint(Dataset):
    def __init__(self, root, size=256, min_frac=0.2, max_frac=0.5, center_prob=0.2):
        self.paths = []
        for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.webp"):
            self.paths += glob.glob(os.path.join(root, "**", ext), recursive=True)
        if not self.paths:
            raise RuntimeError(f"No images under {root}")
        self.size = size
        self.min_frac = min_frac
        self.max_frac = max_frac
        self.center_prob = center_prob
        self.tfm = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)  # [-1,1]
        ])

    def _make_qmap(self, H, W, mask_unknown, patch_ratio):
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"
        )
        rho = torch.sqrt(xx**2 + yy**2).clamp(0, 1)
        theta = torch.atan2(yy, xx) / math.pi  # -1..1
        pr = torch.full((H, W), patch_ratio, dtype=torch.float32)
        return torch.stack([mask_unknown, xx, yy, rho, theta, pr], dim=0)

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        x0 = self.tfm(img)  # (3,S,S) in [-1,1]
        C, S, _ = x0.shape

        # random patch
        side = random.uniform(self.min_frac, self.max_frac) * S
        side = int(max(8, round(side)))
        if random.random() < self.center_prob:
            x0c = S // 2 - side // 2
            y0c = S // 2 - side // 2
        else:
            x0c = random.randint(0, S - side)
            y0c = random.randint(0, S - side)
        x1c, y1c = x0c + side, y0c + side

        context = torch.zeros_like(x0)
        context[:, y0c:y1c, x0c:x1c] = x0[:, y0c:y1c, x0c:x1c]

        mask_unknown = torch.ones(1, S, S)
        mask_unknown[:, y0c:y1c, x0c:x1c] = 0.0

        qmap = self._make_qmap(S, S, mask_unknown.squeeze(0), patch_ratio=side / S)
        return x0, context, qmap, mask_unknown

# ---------- EMA ----------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}

    def update(self, model):
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            self.shadow[n].mul_(self.decay).add_(p.data, alpha=1-self.decay)

    def apply_to(self, model):
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.shadow[n])

# ---------- Train config ----------
from dataclasses import dataclass
@dataclass
class TrainCfg:
    data_root: str = "ADS_smith_chart_plots"
    size: int = 256
    batch_size: int = 8
    num_workers: int = 4
    min_frac: float = 0.2
    max_frac: float = 0.5
    center_prob: float = 0.2
    lr: float = 2e-4
    timesteps: int = 1000
    max_steps: int = 500_000
    log_every: int = 200
    ckpt_every: int = 5_000
    out_dir: str = "runs/pqdiff_trf_patch"
    device: str = "cuda"
    amp: bool = True
    # 重建 loss 權重/型態
    lambda_recon: float = 0.0
    recon_loss_type: str = "l1"   # "l1" | "smoothl1" | "l2"

def _recon_loss(x0_hat, x0, mask_unknown, kind="l1"):
    if kind == "l2":
        return (((x0_hat - x0) ** 2) * mask_unknown).mean()
    if kind == "smoothl1":
        return F.smooth_l1_loss(x0_hat * mask_unknown, x0 * mask_unknown)
    return (torch.abs(x0_hat - x0) * mask_unknown).mean()

# ---------- train ----------
def train():
    cfg = TrainCfg()
    os.makedirs(cfg.out_dir, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    ds = RandomPatchOutpaint(
        cfg.data_root, size=cfg.size,
        min_frac=cfg.min_frac, max_frac=cfg.max_frac, center_prob=cfg.center_prob
    )
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    num_workers=cfg.num_workers, pin_memory=True, drop_last=True)

    net = UViTDiffusion(DiffTransformerConfig(
        in_ch=3, ctx_ch=3, qmap_ch=6, out_ch=3,
        patch=16, dim=768, depth=12, heads=8, mlp_ratio=4.0, drop=0.0, t_dim=256
    )).to(device)

    ema = EMA(net, decay=0.999)
    sched = CosineBetaScheduler(timesteps=cfg.timesteps, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    # ---------- 檢查現有權重 ----------
    ckpts = sorted([f for f in os.listdir(cfg.out_dir) if f.endswith(".pt")])
    if ckpts:
        latest_ckpt = os.path.join(cfg.out_dir, ckpts[-1])
        print(f"[INFO] Found checkpoint: {latest_ckpt}")
        state = torch.load(latest_ckpt, map_location=device)
        net.load_state_dict(state["model"])
        if "ema" in state:
            ema.shadow = {k: v.to(device) for k, v in state["ema"].items()}
        if "opt" in state:
            opt.load_state_dict(state["opt"])
        step = state.get("step", 0)
        print(f"[RESUME] step={step}")
    else:
        step = 0
        print("[INFO] No checkpoint found. Starting from scratch.")

    net.train()
    while step < cfg.max_steps:
        for x0, ctx, qmap, m_unknown in dl:
            step += 1
            x0 = x0.to(device)
            ctx = ctx.to(device)
            qmap = qmap.to(device)
            m_unknown = m_unknown.to(device)

            B = x0.size(0)
            t = torch.randint(0, cfg.timesteps, (B,), device=device, dtype=torch.long)

            with torch.cuda.amp.autocast(enabled=cfg.amp):
                # forward diffusion
                x_t, eps = sched.sample_xt(x0, t)
                x_t = x_t * m_unknown + x0 * (1 - m_unknown)  # 保留已知區塊

                # predict eps
                t_norm = t.float()/cfg.timesteps
                eps_pred = net(x_t, t_norm, ctx, qmap)

                # loss1: 僅未知區域的噪聲損失
                loss_eps = F.smooth_l1_loss(eps_pred * m_unknown, eps * m_unknown)

                # reconstruct x0_hat from eps_pred
                a = sched.sqrt_alphas_cum[t][:, None, None, None]
                b = sched.sqrt_one_minus_alphas_cum[t][:, None, None, None]
                x0_hat = (x_t - b * eps_pred) / (a + 1e-8)

                # loss2: 重建損失 (未知區域)
                loss_rec = _recon_loss(x0_hat, x0, m_unknown, cfg.recon_loss_type)

                loss = loss_eps + cfg.lambda_recon * loss_rec

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update(net)

            # ---------- logging ----------
            if step % cfg.log_every == 0:
                print(f"[{step}] loss={loss.item():.4f} | eps={loss_eps.item():.4f} | recon={loss_rec.item():.4f}")
                with torch.no_grad():
                    recon = ctx + x0_hat * m_unknown
                    grid = vutils.make_grid(torch.cat([(x0+1)/2, (x_t+1)/2, (recon+1)/2], 0), nrow=B)
                    vutils.save_image(grid, os.path.join(cfg.out_dir, f"vis_{step:06d}.png"))

            # ---------- checkpoint ----------
            if step % cfg.ckpt_every == 0:
                ckpt_path = os.path.join(cfg.out_dir, f"ckpt_{step:06d}.pt")
                torch.save({
                    "model": net.state_dict(),
                    "ema": {k: v.cpu() for k, v in ema.shadow.items()},
                    "opt": opt.state_dict(),
                    "step": step,
                    "cfg": vars(cfg),
                }, ckpt_path)
                print(f"[CKPT] saved {ckpt_path}")

            if step >= cfg.max_steps:
                break

    ema.apply_to(net)
    torch.save(net.state_dict(), os.path.join(cfg.out_dir, "model_ema_final.pt"))
    print("Done.")


if __name__ == "__main__":
    train()
