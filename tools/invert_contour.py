# invert_contour.py
import os
from typing import List, Tuple, Dict
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import cm


from tools.completion_tools import mc_dropout_inpaint, load_generator
from tools.plot_tools import gamma_polar_to_cart, load_lpwave_points

from typing import List, Tuple, Dict, Union
import numpy as np
from PIL import Image
from matplotlib import cm

ArrayLike = Union[np.ndarray, List[float], Tuple[float, ...]]

# ---------- 1) 解析 lpwave / 多格式 known_points ----------
def parse_known_points_from_lpwave(known_points) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    將多種可能格式轉成 X, Y, VAL（皆為 1D np.ndarray）
    支援：
    - list[ (x,y,val), ... ]
    - dict 例如：
        {'x': [...], 'y': [...], 'val': [...]}
        {'X': [...], 'Y': [...], 'V': [...]}
        {'points': [(x,y,val), ...]}
        {'xyv': Nx3 array}
        {'x': Nx1, 'y': Nx1, 'value': Nx1}
    - 任何含有 'x','y' 與 'val'/'value'/'V' 欄位的物件
    """
    # 1) list of tuples
    if isinstance(known_points, (list, tuple)) and len(known_points) > 0 and isinstance(known_points[0], (list, tuple)):
        arr = np.asarray(known_points, dtype=float)
        if arr.shape[1] < 3:
            raise ValueError("known_points tuples must be (x, y, val).")
        X, Y, VAL = arr[:, 0], arr[:, 1], arr[:, 2]
        return X, Y, VAL

    # 2) dict-like
    if isinstance(known_points, dict):
        d = known_points
        # a) direct arrays
        keys_lower = {k.lower(): k for k in d.keys()}
        def get_any(*names):
            for nm in names:
                if nm in keys_lower:
                    return d[keys_lower[nm]]
            return None

        x = get_any('x')
        y = get_any('y')
        v = get_any('val', 'value', 'v')

        if x is not None and y is not None and v is not None:
            X = np.asarray(x, dtype=float).reshape(-1)
            Y = np.asarray(y, dtype=float).reshape(-1)
            VAL = np.asarray(v, dtype=float).reshape(-1)
            n = min(len(X), len(Y), len(VAL))
            return X[:n], Y[:n], VAL[:n]

        # b) points container
        pts = get_any('points', 'xyv')
        if pts is not None:
            arr = np.asarray(pts, dtype=float)
            if arr.ndim == 2 and arr.shape[1] >= 3:
                return arr[:, 0], arr[:, 1], arr[:, 2]

    # 3) ndarray Nx3
    if isinstance(known_points, np.ndarray) and known_points.ndim == 2 and known_points.shape[1] >= 3:
        return known_points[:, 0], known_points[:, 1], known_points[:, 2]

    raise ValueError("Unsupported known_points format for lpwave.")

# ---------- 2) jet LUT & 反查 s ----------
def _build_jet_lut(n: int = 1024) -> np.ndarray:
    cmap = cm.get_cmap('jet', n)
    xs = np.linspace(0, 1, n)
    return cmap(xs)[:, :3].astype(np.float64)

def _rgb_to_s_nn(rgb: np.ndarray, lut: np.ndarray, batch: int = 4096) -> np.ndarray:
    """
    以最近鄰在 jet-LUT 反查 s。加上分批避免一次性記憶體炸裂。
    rgb: (N,3) in [0,1]
    """
    N = rgb.shape[0]
    M = lut.shape[0]
    idx_all = np.empty(N, dtype=np.int64)
    for start in range(0, N, batch):
        end = min(start + batch, N)
        chunk = rgb[start:end]               # (B,3)
        diff = chunk[:, None, :] - lut[None, :, :]  # (B,M,3)
        dist2 = np.sum(diff * diff, axis=2)         # (B,M)
        idx_all[start:end] = np.argmin(dist2, axis=1)
    s = idx_all.astype(np.float64) / (M - 1)
    return s

# ---------- 3) 穩健線性解 + 異常值剔除 ----------
def _theil_sen_a_b(s: np.ndarray, v: np.ndarray, tol: float = 1e-9) -> Tuple[float, float]:
    """Theil–Sen：pairwise slopes 中位數作 b，a=median(v - b*s)。"""
    us, inv = np.unique(s, return_inverse=True)
    if len(us) < 2:
        return np.nan, np.nan
    v_med = np.zeros_like(us)
    for i in range(len(us)):
        v_med[i] = np.median(v[inv == i])
    if len(us) == 2:
        s1, s2 = us; v1, v2 = v_med
        if abs(s2 - s1) < tol:
            return np.nan, np.nan
        b = (v2 - v1) / (s2 - s1)
        a = v1 - b * s1
        return float(a), float(b)
    slopes = []
    for i in range(len(us)):
        for j in range(i+1, len(us)):
            ds = us[j] - us[i]
            if abs(ds) >= tol:
                slopes.append((v_med[j] - v_med[i]) / ds)
    if not slopes:
        return np.nan, np.nan
    b = float(np.median(slopes))
    a = float(np.median(v_med - b * us))
    return a, b

def _mad_mask(residuals: np.ndarray, k: float = 3.5) -> np.ndarray:
    """MAD-based outlier mask。k=3.5 較嚴謹，回傳 True 代表保留（非離群）。"""
    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med)) + 1e-12
    z = 0.6745 * (residuals - med) / mad
    return np.abs(z) <= k

# ---------- 4) 影像取樣 ----------
def sample_rgb(img_rgb01: np.ndarray, xy: Tuple[int, int], radius: int = 3) -> np.ndarray:
    h, w, _ = img_rgb01.shape
    x, y = int(xy[0]), int(xy[1])
    x0 = max(0, x - radius); x1 = min(w, x + radius + 1)
    y0 = max(0, y - radius); y1 = min(h, y + radius + 1)
    patch = img_rgb01[y0:y1, x0:x1, :]
    return patch.reshape(-1, 3).mean(axis=0)

# ---------- 5) 主函式：可吃 lpwave 大量點 ----------
def fit_color_value_mapping_jet_from_lpwave(
    image_path: str,
    known_points_or_lpwave: Union[List[Tuple[int,int,float]], Dict, np.ndarray],
    sample_radius: int = 2,
    bg_white_thresh: float = 0.85,
    tol: float = 1e-9,
    outlier_reject: bool = True
) -> Dict:
    """
    依 'jet' 反查 s，直接用穩健方法解 value = a + b*s。
    - known_points_or_lpwave：可為 list[(x,y,val)], dict, 或 Nx3 ndarray（支援 lpwave 場景）
    - outlier_reject：啟用 MAD 以剔除異常點（建議對「一堆點」開啟）
    返回：
      {'cmap','a','b','rmse','lut','used_points','inliers'}
    """
    # 解析 lpwave / known_points
    X, Y, VAL = parse_known_points_from_lpwave(known_points_or_lpwave)
    if len(VAL) < 2:
        raise ValueError("Need at least two points to determine a,b.")

    # 讀圖
    img = Image.open(image_path).convert("RGB")
    img_rgb01 = np.asarray(img, dtype=np.float64) / 255.0

    # 批量取樣
    RGB = np.stack([sample_rgb(img_rgb01, (x, y), radius=sample_radius) for x, y in zip(X, Y)], axis=0)

    # 過濾「近白背景」
    keep_bg = np.linalg.norm(RGB - 1.0, axis=1) > (1.0 - bg_white_thresh)
    if keep_bg.sum() < 2:
        keep_bg = np.ones(len(RGB), dtype=bool)
    RGB = RGB[keep_bg]; VAL = VAL[keep_bg]

    # 反查 s
    lut = _build_jet_lut(1024)
    s = _rgb_to_s_nn(RGB, lut)

    # 初步解 a,b
    a, b = _theil_sen_a_b(s, VAL, tol=tol)
    if np.isnan(a) or np.isnan(b):
        return {'cmap': 'jet', 'a': float('nan'), 'b': float('nan'),
                'rmse': float('nan'), 'lut': lut, 'used_points': int(len(VAL)), 'inliers': 0}

    # 異常值剔除（可關閉）
    inlier_mask = np.ones_like(VAL, dtype=bool)
    if outlier_reject and len(VAL) >= 6:
        res = VAL - (a + b * s)
        inlier_mask = _mad_mask(res, k=3.5)
        if inlier_mask.sum() >= 2:
            a, b = _theil_sen_a_b(s[inlier_mask], VAL[inlier_mask], tol=tol)

    # RMSE（以最終內點計）
    if np.isnan(a) or np.isnan(b):
        rmse = np.nan
        inliers = 0
    else:
        res_final = VAL[inlier_mask] - (a + b * s[inlier_mask])
        rmse = float(np.sqrt(np.mean(res_final * res_final)))
        inliers = int(inlier_mask.sum())

    return {
        'cmap': 'jet',
        'a': float(a),
        'b': float(b),
        'rmse': rmse,
        'lut': lut,
        'used_points': int(len(VAL)),
        'inliers': inliers
    }

# ----------------------------
# （可选）把反推出的数值场画为等高线做个 sanity check
# ----------------------------
def save_quick_contour(value_map: np.ndarray, out_png: str, levels: int = 20, cmap: str = "jet"):
    """
    輸出 contourf 圖，但在數值層級就先把圓外的值設為 NaN。
    value_map 假設是 NxN，中心 (N/2, N/2) 為 Smith 圓心。
    """


    # 畫圖
    plt.figure(figsize=(6, 5))
    cs = plt.contourf(value_map, levels=levels, cmap=cmap)
    plt.colorbar(cs)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()
    print("[OK] saved with masked NaN:", out_png)



def build_known_from_lpwave(
    lpwave_path: str,
    metric: str = "PAEffWaves[%]",
    k_samples: int = 32,
    seed: int = 42,
    mag_n: int = 100,
    ang_n: int = 200,
    levels: int = 50,
    dpi: int = 180,
    figsize_inch: float = 2.56,
    out_dir: str = "outputs",
) -> Dict:
    """
    讀 LPwave → 畫一張「不裁切」極座標等高線參考圖 → 從 LPwave 隨機挑 k 個點，
    轉為該參考圖的像素座標 (x,y) 搭配真值 metric，組成 known 列表。

    回傳:
      {
        "ref_png": str,              # 參考圖路徑（不裁切，後續 invert 時要用這張）
        "known":   List[(x,y,val)],  # 以像素為座標的已知點
        "image_size": (H, W),        # 參考圖尺寸，像素
        "candidates": int            # LPwave 總點數（供除錯參考）
      }
    """
    import os
    os.makedirs(out_dir, exist_ok=True)

    # 1) 讀 LPwave
    cols, data = load_lpwave_points(lpwave_path)
    if "Gamma" not in cols or "Phase[deg]" not in cols or metric not in cols:
        raise KeyError(f"LPwave 檔缺必要欄位（Gamma / Phase[deg] / {metric}）。可用欄位: {cols}")

    idx_gamma = cols.index("Gamma")
    idx_phase = cols.index("Phase[deg]")
    idx_y     = cols.index(metric)

    gamma = data[:, idx_gamma]            # ρ ∈ [0,1]
    phase_deg = data[:, idx_phase]        # 角度
    yval  = data[:, idx_y].astype(float)  # metric 真值

    # 2) 先畫一張「不裁切」的參考圖（之後反推與取色都用這張）
    #    這裡照你 contour 的流程先做內插再 contourf（不 tight，避免像素座標被裁切）
    re, im = gamma_polar_to_cart(gamma, phase_deg)
    points = np.column_stack([re, im])

    mag_unique   = np.linspace(0, 1, mag_n)
    angle_unique = np.linspace(-np.pi, np.pi, ang_n)
    mag_grid, angle_grid = np.meshgrid(mag_unique, angle_unique, indexing="xy")
    real_grid = mag_grid * np.cos(angle_grid)
    imag_grid = mag_grid * np.sin(angle_grid)

    from scipy.interpolate import griddata
    Zi = griddata(points, yval, (real_grid, imag_grid), method="linear")
    if np.isnan(Zi).all():
        Zi = griddata(points, yval, (real_grid, imag_grid), method="nearest")

    base = os.path.splitext(os.path.basename(lpwave_path))[0]
    ref_png = os.path.join(out_dir, f"{base}_{metric.replace('%','pct').replace('/','_')}_inversion_ref.png")

    fig = plt.figure(figsize=(figsize_inch, figsize_inch), dpi=dpi)
    ax = fig.add_subplot(111, projection='polar')
    ax.contourf(angle_grid, mag_grid, Zi, cmap="jet", levels=levels)
    ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_position([0, 0, 1, 1])  # 填滿 figure
    fig.canvas.draw()

    # 參考圖像素尺寸（不裁切）
    W = int(round(fig.get_figwidth() * fig.get_dpi()))
    H = int(round(fig.get_figheight() * fig.get_dpi()))

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(ref_png)
    plt.close(fig)

    # 3) 把 LPwave 的 (theta, r) 轉成該參考圖的像素座標
    #    利用一個相同尺寸的臨時 polar 軸，透過 transData 取得 display 坐標，再做 y 翻轉
    rs = np.random.RandomState(seed)
    N = len(gamma)
    pick_idx = rs.choice(N, size=min(k_samples, N), replace=False)

    theta = np.deg2rad(phase_deg[pick_idx])
    r     = np.clip(gamma[pick_idx], 0.0, 1.0)
    val   = yval[pick_idx]

    fig2 = plt.figure(figsize=(figsize_inch, figsize_inch), dpi=dpi)
    ax2  = fig2.add_subplot(111, projection='polar')
    fig2.canvas.draw()
    disp = ax2.transData.transform(np.vstack([theta, r]).T)  # (K,2) display 座標（像素，原點在左下）
    plt.close(fig2)

    x_pix = np.clip(np.rint(disp[:, 0]).astype(int), 0, W - 1)
    y_pix = np.clip(np.rint((H - 1) - disp[:, 1]).astype(int), 0, H - 1)  # 翻轉成影像原點在左上
    known = [(int(x), int(y), float(v)) for x, y, v in zip(x_pix, y_pix, val)]

    return {
        "ref_png": ref_png,
        "known": known,
        "image_size": (H, W),
        "candidates": int(N),
    }


import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# 假設你已經有這些函式/物件（和你前面的程式一致）：
# _build_jet_lut(n), _rgb_to_s_nn(rgb, lut)

def reconstruct_value_field_from_image(
    image_path: str,
    res_fit: dict,                 # {'a','b','lut'}
    downsample: int = 2,
    bg_white_thresh: float = 0.75
):
    """
    將整張 heatmap 反推成 value 場（背景為 NaN）。
    回傳：Xgrid, Ygrid, Vgrid, img_np
    """
    img = Image.open(image_path).convert("RGB")
    img_np = np.asarray(img, dtype=np.uint8)
    H, W, _ = img_np.shape

    # 取樣網格（整張圖）
    ys = np.arange(0, H, downsample)
    xs = np.arange(0, W, downsample)
    YY, XX = np.meshgrid(ys, xs, indexing='ij')   # (Hy, Wx)

    # 擷取 RGB 並正規化到 [0,1]；展平成 (N,3)
    RGB = img_np[YY, XX, :].astype(np.float64) / 255.0     # (Hy, Wx, 3)
    Hy, Wx, _ = RGB.shape
    RGB_flat = RGB.reshape(-1, 3)                           # (N,3)，N=Hy*Wx

    # 背景遮罩（接近白）：在最後一維（顏色軸）算範數
    keep = np.linalg.norm(RGB_flat - 1.0, axis=1) > (1.0 - bg_white_thresh)   # (N,)

    # 反查 s 並推回 value
    s = np.full(RGB_flat.shape[0], np.nan, dtype=np.float64)  # (N,)
    if keep.any():
        s[keep] = _rgb_to_s_nn(RGB_flat[keep], res_fit["lut"])  # 這裡就不會爆
    V = res_fit["a"] + res_fit["b"] * s                       # (N,)

    # 重塑成網格
    Vgrid = V.reshape(Hy, Wx)
    Xgrid = XX.astype(np.float64)                              # (Hy, Wx)
    Ygrid = YY.astype(np.float64)                              # (Hy, Wx)

    return Xgrid, Ygrid, Vgrid, img_np


def plot_value_contour_lines(
    image_path: str,
    res_fit: dict,                 # {'a','b','lut'}
    downsample: int = 2,
    bg_white_thresh: float = 0.98,
    levels=None,                   # 例如 np.arange(-40, -10+1e-9, 2.0)
    vmin=None, vmax=None, vstep=None,  # 或用這三個產生等高線刻度
    linewidth: float = 0.9,
    show_image: bool = False,      # 需求：只畫等高線 → 預設 False
):
    # 反推整圖的數值場
    Xg, Yg, Vg, img_np = reconstruct_value_field_from_image(
        image_path, res_fit, downsample=downsample, bg_white_thresh=bg_white_thresh
    )
    H, W, _ = img_np.shape

    # 等高線刻度
    if levels is None and (vmin is not None and vmax is not None and vstep is not None):
        levels = np.arange(vmin, vmax + 1e-12, vstep)
    if levels is None:
        # 自動：忽略 NaN 後 20 等分
        valid = np.isfinite(Vg)
        if valid.any():
            vmin_auto, vmax_auto = np.nanpercentile(Vg[valid], [2, 98])
            levels = np.linspace(vmin_auto, vmax_auto, 20)
        else:
            levels = 20  # 交給 matplotlib 決定

    plt.figure(figsize=(8, 6))
    if show_image:
        plt.imshow(img_np, origin='upper', extent=[0, W, H, 0], alpha=0.35)

    cs = plt.contour(Xg, Yg, Vg, levels=levels, colors='k', linewidths=linewidth)
    plt.clabel(cs, inline=True, fontsize=8, fmt="%.2f")

    plt.title(f"Value Contours from Color (a={res_fit['a']:.3f}, b={res_fit['b']:.3f})")
    plt.xlabel("X (px)"); plt.ylabel("Y (px)")
    plt.xlim(0, W); plt.ylim(H, 0)  # 影像座標 y 向下
    plt.tight_layout()
    plt.show()


# ----------------------------
# 示例
# ----------------------------
if __name__ == "__main__":
    APP_TITLE = "LPwave Contour & Completion (Binary Responses)"
    OUTPUT_DIR = "outputs"
    MODEL_WEIGHTS = os.environ.get("GEN_WEIGHTS", "../model/generator_UNET256.pth")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    GEN = load_generator(MODEL_WEIGHTS, device=device, base=64, drop2d=0.2, trans_depth=12, trans_heads=8)
    LP = r"C:\Users\Max\Downloads\20250904_xn50_ntut\20250904_xn50_ntut\B5_ib_650uA_Vc_3V_ZS_21p42_pj10p97_lp1.lpwave"  # 換成你的檔案
    metric = "PAEffWaves[%]"

    lpwave = build_known_from_lpwave(
        LP, metric=metric, k_samples=32, mag_n=100, ang_n=200, levels=50,
        dpi=256, figsize_inch=2.56, out_dir="outputs"
    )


    res = fit_color_value_mapping_jet_from_lpwave(lpwave['ref_png'], lpwave['known'])  # or lpwave_arr
    print(res['a'], res['b'], res['rmse'], res['inliers'])

    plot_value_contour_lines(
        "../outputs/inpaint_14b6af3a.png", res,
        downsample=2,
        bg_white_thresh=0.98,
        vmin=0, vmax=100, vstep=2.0,  # 或 levels=np.arange(...)
        show_image=False  # 只要線條
    )

    #grid_x, grid_y, grid_v = value_from_res("../outputs/inpaint_14b6af3a.png", lpwave['known'], res, show_image=True)


