import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
from infer_transformer import load_diff_transformer, mc_dropout_inpaint_trf, mask_image_center, UViTDiffusion
from transformer_denoiser import DiffTransformerConfig

MODEL_WEIGHTS = os.environ.get("GEN_WEIGHTS", "runs/pqdiff_trf_patch/ckpt_230000.pt")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def to_tensor(img_pil, size=256):
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    return tfm(img_pil)

def denorm(x):
    return (x * 0.5 + 0.5).clamp(0, 1)

def mask_center(img_t, ratio=0.25):
    """把圖片中心區塊遮起來"""
    _, H, W = img_t.shape
    cx, cy = W // 2, H // 2
    half = int(min(H, W) * ratio / 2)
    mask = torch.zeros((1, H, W), device=device)
    mask[:, cy-half:cy+half, cx-half:cx+half] = 1.0
    return img_t * (1 - mask), mask

@torch.no_grad()
def test_diffusion(model_path, img_path, save_dir="test_out"):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 載入模型
    cfg = DiffTransformerConfig()
    model = load_diff_transformer(MODEL_WEIGHTS, device=device)
    model.eval()

    # 載入圖片
    img = Image.open(img_path).convert("RGB")
    img_t = to_tensor(img).unsqueeze(0).to(device)

    # 遮擋
    masked, mask = mask_image_center(img_t[0], mask_size=100)
    masked = masked.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)

    # 使用 diffusion 一步步重建
    result = mc_dropout_inpaint_trf(model,img, steps=100)


    print(f"[OK] saved results to {save_dir}")

if __name__ == "__main__":
    test_diffusion(
        model_path="runs/pqdiff_trf_patch/ckpt_035000.pt",
        img_path="test_data/contour_v0p7_f750000000p0ppng.png"
    )