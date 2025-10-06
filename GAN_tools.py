import os, uuid, torch
from torch import nn
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

# 依你專案的實作匯入
# from train import mask_image

def _denorm(x: torch.Tensor) -> torch.Tensor:
    # x: [-1,1] -> [0,1]
    return (x * 0.5 + 0.5).clamp(0, 1)

@torch.no_grad()
def mc_dropout_inpaint_trf_transformer(
    net: nn.Module,
    img_pil: Image.Image,
    mask_size: int = 100,
    n_samples: int = 50,             # MC Dropout 次數
    save_dir: str = "outputs2",
    steps: int = 0                   # 為了與另一版本介面相容，這裡不使用
):
    """
    使用 Transformer 生成器的 MC Dropout inpainting。
    - 與 diffusion 版函式保持相同的回傳結構與鍵名。
    - 會啟用 dropout (net.train())，再以 no_grad 重複前向 n_samples 次。
    - 'uncertainty' 會輸出以 std map 可視化的圖片路徑。
    """
    os.makedirs(save_dir, exist_ok=True)
    device = next(net.parameters()).device

    # ---- 前處理 ----
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # [-1,1]
    ])

    img_t = transform(img_pil).to(device)       # (3,H,W) in [-1,1]
    img_b = img_t.unsqueeze(0)                  # (1,3,H,W)

    # 產生遮罩與 masked 影像
    # 注意：此處假設 mask_image(x, mask_size) -> (masked, mask)
    # - masked: (3,H,W) in [-1,1]
    # - mask:   (1,H,W)，1 表示遮蔽(未知)，0 表示已知
    masked, mask = mask_image(img_b[0].clone(), mask_size=mask_size)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    masked_b = masked.unsqueeze(0)              # (1,3,H,W)
    mask_b   = mask.unsqueeze(0)                # (1,1,H,W)

    # 模型輸入：拼成 (1,4,H,W) = [masked(3ch), mask(1ch)]
    x_in = torch.cat([masked_b, mask_b], dim=1)

    # ---- 啟用 Dropout 並進行 MC 前向 ----
    was_training = net.training
    net.train()                                  # 啟用 dropout
    outs = []
    for _ in range(max(1, int(n_samples))):
        out = net(x_in)                          # 期望 (1,3,H,W) in [-1,1]
        outs.append(out.cpu())
    # 還原先前模式
    if not was_training:
        net.eval()

    outs = torch.stack(outs, dim=0)              # (N,1,3,H,W)
    mean = outs.mean(dim=0).squeeze(0)           # (3,H,W)
    std  = outs.std(dim=0).squeeze(0)            # (3,H,W)

    # ---- 視覺化 ----
    orig_vis   = _denorm(img_b.squeeze(0).cpu())
    masked_vis = _denorm(masked_b.squeeze(0).cpu())
    mean_vis   = _denorm(mean)
    residual   = torch.abs(orig_vis - mean_vis)  # 在 [0,1] 空間比較直觀

    # 不確定度（std）做單通道平均並正規化到 [0,1]，再複到 3 通道方便存檔
    std_map = std.mean(dim=0, keepdim=True)                  # (1,H,W)
    std_map_norm = (std_map - std_map.min()) / (std_map.max() - std_map.min() + 1e-8)
    std_vis = std_map_norm.repeat(3, 1, 1)                   # (3,H,W)

    # ---- 存檔 ----
    uid = uuid.uuid4().hex[:8]
    p_masked    = os.path.join(save_dir, f"masked_{uid}.png")
    p_mean      = os.path.join(save_dir, f"inpaint_{uid}.png")
    p_uncert    = os.path.join(save_dir, f"uncertainty_{uid}.png")
    p_residual  = os.path.join(save_dir, f"residual_{uid}.png")

    save_image(masked_vis, p_masked)
    save_image(mean_vis,   p_mean)
    save_image(std_vis,    p_uncert)
    save_image(residual,   p_residual)

    # ---- 回傳與統計 ----
    return {
        "masked": p_masked,
        "mean": p_mean,
        "uncertainty": p_uncert,  # 與 diffusion 版鍵名一致；這裡給 std map
        "residual": p_residual,
        "metrics": {
            "residual_mean": float(residual.mean().item()),
            "uncertainty_min": float(std_map.min().item()),
            "uncertainty_max": float(std_map.max().item()),
            "uncertainty_mean": float(std_map.mean().item()),
            "n_samples": int(n_samples),
        }
    }
