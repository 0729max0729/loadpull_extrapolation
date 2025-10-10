# plot_from_file.py
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import griddata


def _try_parse_floats(parts):
    vals = []
    for p in parts:
        ps = p.strip().strip('"').strip("'")
        vals.append(float(ps))
    return vals


def parse_lpwave_file(file_path: str):
    """
    讀取 .lpwave/.csv 文字檔，支援兩種行格式：
      A) 5 欄: [Vlow, RFfreq, imag_indexs11, real_indexs11, PAE]
      B) 7 欄: [Vlow, numf, M, RFfreq, imag_indexs11, real_indexs11, PAE]
    會統一回傳 ndarray shape=(N,5)，欄序為 [Vlow, RFfreq, imag, real, PAE]
    """
    rows5 = []
    rows7 = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ("," not in ln):
                continue
            parts = [p.strip() for p in ln.split(",")]
            # 只接受 5 或 7 欄的純數字行
            if len(parts) not in (5, 7):
                continue
            try:
                vals = _try_parse_floats(parts)
            except ValueError:
                continue
            if len(vals) == 5:
                rows5.append(vals)
            elif len(vals) == 7:
                rows7.append(vals)

    if not rows5 and not rows7:
        raise RuntimeError("檔案中沒有符合的數據列（5 或 7 欄的逗號分隔純數字）。")

    out = []

    # 5 欄：直接採用
    for Vlow, RFfreq, imag_s11, real_s11, PAE in rows5:
        out.append([Vlow, RFfreq, imag_s11, real_s11, PAE])

    # 7 欄：依依賴順序 [Vlow, numf, M, RFfreq, imag_indexs11, real_indexs11, PAE]
    # 轉為統一欄序 [Vlow, RFfreq, imag, real, PAE]
    for row in rows7:
        Vlow = row[0]
        RFfreq = row[3]
        imag_s11 = row[4]
        real_s11 = row[5]
        PAE = row[6]
        out.append([Vlow, RFfreq, imag_s11, real_s11, PAE])

    arr = np.asarray(out, dtype=np.float64)
    return arr


def polar_contour_from_rows(rows,
                            grid_mag=100, grid_ang=200,
                            levels=50, cmap='jet',
                            outdir='out_lpwave',
                            chip_number=''):
    """
    rows: ndarray (N,5) with columns [Vlow, RFfreq, imag, real, PAE]
    以 (Vlow, RFfreq) 分組，畫 polar 等高線（角度, 幅值）。
    值域固定 vmin=0, vmax=100。
    """
    os.makedirs(outdir, exist_ok=True)

    Vlow = rows[:, 0]
    Freq = rows[:, 1]
    imag = rows[:, 2]
    real = rows[:, 3]
    pae  = rows[:, 4]

    uniq_v = np.unique(Vlow)
    uniq_f = np.unique(Freq)

    # 極座標網格（角度×幅值）
    mag_unique   = np.linspace(0.0, 1.0, grid_mag)
    angle_unique = np.linspace(-np.pi, np.pi, grid_ang)
    mag_grid, angle_grid = np.meshgrid(mag_unique, angle_unique)

    # 轉直角座標用來插值
    real_grid = mag_grid * np.cos(angle_grid)
    imag_grid = mag_grid * np.sin(angle_grid)

    # 等高線層級固定在 0~100
    if isinstance(levels, int):
        levels_arr = np.linspace(0.0, 100.0, max(2, levels))
    else:
        # 若外部傳了自訂 levels 陣列，仍確保位於 [0,100]
        levels_arr = np.clip(np.asarray(levels, dtype=np.float64), 0.0, 100.0)

    count = 0
    for v in uniq_v:
        for f in uniq_f:
            mask = (Vlow == v) & (Freq == f)
            if not np.any(mask):
                continue

            re = real[mask]
            im = imag[mask]
            yy = pae [mask]

            if re.size < 3:
                # 點太少不畫
                continue

            points = np.column_stack([re, im])
            Z = griddata(points, yy, (real_grid, imag_grid), method='linear')

            # 補洞：用最近鄰補 NaN
            Z_nn = griddata(points, yy, (real_grid, imag_grid), method='nearest')
            if Z is None or np.isnan(Z).all():
                Z = Z_nn
            else:
                Z = np.where(np.isnan(Z), Z_nn, Z)

            # 值域限制在 [0,100]
            Z = np.clip(Z, 0.0, 100.0)

            # 畫 polar contour（x=angle, y=mag）
            fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(2.8, 2.8))
            cs = ax.contourf(angle_grid, mag_grid, Z, cmap=cmap, levels=levels_arr)

            ax.axis("scaled")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_ylim(0, 1)

            fn = f"{chip_number}_contour_v{v}_f{f}.png".replace(".", "p")
            out_png = os.path.join(outdir, fn)
            plt.savefig(out_png, bbox_inches="tight", pad_inches=0.1, dpi=180)
            plt.close(fig)
            count += 1
            print(f"[OK] {out_png}")

    if count == 0:
        print("沒有任何分組成功繪圖（可能有效點數不足？）")


# ---------------- 批次處理 ----------------
FOLDER_PATH = r"ADS_loadpull_data_90nm"
OUTDIR = "ADS_smith_chart_plots"

GRID_MAG = 100
GRID_ANG = 200
LEVELS   = 15
CMAP     = "jet"

def batch_process(folder: str):
    folder = Path(folder)
    outdir = Path(OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)

    # 只抓 .csv / .lpwave 皆可
    files = sorted(list(folder.glob("*.lpwave")) + list(folder.glob("*.csv")))

    if not files:
        print(f"[WARN] 找不到 .lpwave 或 .csv 檔案於 {folder}")
        return

    print(f"[INFO] 共 {len(files)} 個檔案")

    for f in files:
        try:
            print(f"[RUN] {f.name}")
            rows = parse_lpwave_file(str(f))

            polar_contour_from_rows(
                rows,
                grid_mag=GRID_MAG,
                grid_ang=GRID_ANG,
                levels=LEVELS,
                cmap=CMAP,
                outdir=str(outdir),
                chip_number=str(f.stem)  # 檔名（不含副檔名）做前綴
            )

            print(f"[OK ] {f.stem} 完成")
        except Exception as e:
            print(f"[FAIL] {f.name}: {e}")

if __name__ == "__main__":
    batch_process(FOLDER_PATH)
