# app.py
import os
import io
import json
import zipfile

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from PIL import Image
import numpy as np
from matplotlib import cm

# ---- tools ----
from tools.plot_tools import lpwave_to_cropped_contour
# GAN 流派
from tools.completion_tools import load_generator, mc_dropout_inpaint
# Transformer 流派
from tools.infer_transformer import mc_dropout_inpaint_trf, load_diff_transformer
# 反推工具（含自動從 LPwave 取 known）
from tools.invert_contour import (
    build_known_from_lpwave,
    fit_color_value_mapping_jet_from_lpwave,
    reconstruct_value_field_from_image
)

# ----------------- 基本設定 -----------------
APP_TITLE   = "LPwave Contour & Completion (Expanded)"
OUTPUT_DIR  = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 權重路徑（可用環境變數覆蓋）
GAN_WEIGHTS = os.environ.get("GAN_WEIGHTS", "model/generator_UNET256.pth")
TRF_WEIGHTS = os.environ.get("TRF_WEIGHTS", os.environ.get("GEN_WEIGHTS", "runs/pqdiff_trf_patch/ckpt_495000.pt"))

app = FastAPI(title=APP_TITLE)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

GEN_GAN = None  # GAN 生成器
GEN_TRF = None  # Transformer 生成器

# ----------------- 啟動時載入模型 -----------------
@app.on_event("startup")
def _load_model():
    global GEN_GAN, GEN_TRF

    # Transformer
    if TRF_WEIGHTS and os.path.exists(TRF_WEIGHTS):
        try:
            GEN_TRF = load_diff_transformer(TRF_WEIGHTS, device=device)
            print(f"[OK] Transformer loaded on {device}: {TRF_WEIGHTS}")
        except Exception as e:
            GEN_TRF = None
            print(f"[WARN] Failed to load Transformer: {e}")
    else:
        print(f"[WARN] Transformer weights not found at {TRF_WEIGHTS}")

    # GAN
    if GAN_WEIGHTS and os.path.exists(GAN_WEIGHTS):
        try:
            GEN_GAN = load_generator(GAN_WEIGHTS, device=device)
            print(f"[OK] GAN loaded on {device}: {GAN_WEIGHTS}")
        except Exception as e:
            GEN_GAN = None
            print(f"[WARN] Failed to load GAN: {e}")
    else:
        print(f"[WARN] GAN weights not found at {GAN_WEIGHTS}")

@app.get("/", response_class=HTMLResponse)
def index():
    return f"""
    <html>
    <head><title>{APP_TITLE}</title></head>
    <body>
      <h2>LPwave → Contour（直接回傳圖片或 ZIP）</h2>
      <form id="form1" action="/make-contour" method="post" enctype="multipart/form-data" onsubmit="return handleSubmit('form1','btn1', validateLP);">
        <p>LPwave 檔案: <input type="file" name="file" id="lpfile" accept=".lpwave" required></p>
        <p>Metric 欄位 (預設 PAEffWaves[%]): <input type="text" name="metric" value="PAEffWaves[%]"></p>
        <p>mag_n: <input type="number" name="mag_n" value="100"></p>
        <p>ang_n: <input type="number" name="ang_n" value="200"></p>
        <p>levels: <input type="number" name="levels" value="50"></p>
        <p>center_box_px: <input type="number" name="center_box_px" value="100"></p>
        <p>background:
           <select name="background">
             <option value="white">white</option>
             <option value="transparent">transparent</option>
           </select>
        </p>
        <p>return_type:
           <select name="return_type">
             <option value="full">full</option>
             <option value="cropped">cropped</option>
             <option value="both">both (zip)</option>
           </select>
        </p>
        <button type="submit" id="btn1">產生</button>
      </form>

      <hr/>
      <h2>LPwave → 互動式 Smith 圖（多 Metric 疊圖 + 透明度）</h2>
      <form id="form2" action="/interactive-lpwave" method="post" enctype="multipart/form-data" onsubmit="return handleSubmit('form2','btn2', validateLP2);">
        <p>LPwave 檔案: <input type="file" name="file" id="lpfile2" accept=".lpwave" required></p>
        <p>Metrics（逗號分隔）</p>
        <textarea name="metrics" rows="3" style="width:380px;">PAEffWaves[%],PoutWaves[dBm]</textarea>
        <p>是否先做神經網路補全：
           <select name="use_inpaint">
             <option value="yes">yes（建議）</option>
             <option value="no">no（直接用原圖反推）</option>
           </select>
        </p>
        <p>mask_size (px): <input type="number" name="mask_size" value="100"></p>
        <p>mc_samples: <input type="number" name="mc_samples" value="1"></p>
        <p>model_type:
          <select name="model_type">
            <option value="transformer">transformer</option>
            <option value="gan">gan</option>
          </select>
        </p>
        <p>Z0 (Ω): <input type="number" name="z0" value="50" step="0.1"></p>
        <p>預設透明度（0~1，個別可在互動頁再調）：<input type="number" name="alpha" value="0.4" step="0.05" min="0" max="1"></p>
        <button type="submit" id="btn2">開啟互動頁</button>
      </form>

      <script>
        function _checkLp(inputId) {{
          const el = document.getElementById(inputId);
          if (!el.files || !el.files.length) return false;
          return [...el.files].every(f => f.name.toLowerCase().endsWith('.lpwave'));
        }}
        function validateLP() {{
          if (!_checkLp('lpfile')) {{
            alert('只接受 .lpwave 檔案');
            document.getElementById('lpfile').value = '';
            return false;
          }}
          return true;
        }}
        function validateLP2() {{
          if (!_checkLp('lpfile2')) {{
            alert('只接受 .lpwave 檔案');
            document.getElementById('lpfile2').value = '';
            return false;
          }}
          return true;
        }}
        function handleSubmit(formId, btnId, validateFunc) {{
          if (!validateFunc()) return false;
          const btn = document.getElementById(btnId);
          btn.disabled = true;
          btn.innerText = "處理中...";
          btn.style.opacity = "0.6";
          btn.style.cursor = "not-allowed";
          return true;
        }}
      </script>
    </body>
    </html>
    """




# ----------------- 共用輔助 -----------------
def _bytes_response(path: str, filename: str):
    if not os.path.exists(path):
        return JSONResponse({"ok": False, "error": f"file not found: {path}"}, status_code=404)
    ext = os.path.splitext(path)[1].lower()
    media_type = "image/png" if ext == ".png" else "image/jpeg" if ext in [".jpg", ".jpeg"] else "application/octet-stream"
    with open(path, "rb") as f:
        data = f.read()
    headers = {}
    if filename:
        headers["Content-Disposition"] = f'inline; filename="{filename}"'
    return StreamingResponse(io.BytesIO(data), media_type=media_type, headers=headers)

def _zip_response(name_to_path: dict, zip_name: str):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, p in name_to_path.items():
            if isinstance(p, str) and os.path.exists(p):
                zf.write(p, arcname=arcname)
    mem.seek(0)
    headers = {"Content-Disposition": f'attachment; filename="{zip_name}"'}
    return StreamingResponse(mem, media_type="application/zip", headers=headers)

def _select_model(model_type: str):
    """依 model_type 回傳 (model, kind)。若指定不可用則嘗試 fallback。"""
    mt = (model_type or "").lower().strip()
    if mt == "gan":
        if GEN_GAN is not None:
            return GEN_GAN, "gan"
        if GEN_TRF is not None:
            return GEN_TRF, "transformer"
    else:  # 預設 transformer
        if GEN_TRF is not None:
            return GEN_TRF, "transformer"
        if GEN_GAN is not None:
            return GEN_GAN, "gan"
    return None, None

def run_inpaint(
    img_pil: Image.Image,
    model_type: str = "transformer",
    mask_size: int = 100,
    mc_samples: int = 30,
    save_dir: str = OUTPUT_DIR
):
    """
    統一入口：依 model_type 呼叫各自的 inpaint 函式。
    兩種路線皆須回傳：
    {masked, mean, uncertainty, residual, metrics}
    """
    model, kind = _select_model(model_type)

    if model is None:
        raise RuntimeError("No generator available. (Both GAN and Transformer are unavailable)")

    if kind == "transformer":
        return mc_dropout_inpaint_trf(
            model, img_pil, mask_size=mask_size, n_samples=mc_samples, save_dir=save_dir
        )
    else:
        res = mc_dropout_inpaint(
            model, img_pil, mask_size=mask_size, n_samples=mc_samples, save_dir=save_dir
        )
        # 確保必要鍵存在（若你的 GAN 版命名不同，請在這裡做 mapping）
        need = ["masked", "mean", "uncertainty", "residual", "metrics"]
        for k in need:
            if k not in res:
                raise RuntimeError(f"GAN mc_dropout_inpaint result missing key '{k}'")
        return res

# ----------------- API: LPwave → contour -----------------
@app.post("/make-contour")
async def make_contour(
    file: UploadFile = File(...),
    metric: str = Form("PAEffWaves[%]"),
    mag_n: int = Form(100),
    ang_n: int = Form(200),
    levels: int = Form(1),
    center_box_px: int = Form(100),
    background: str = Form("white"),
    return_type: str = Form("full")
):
    # 檔名檢查
    if not file.filename or not file.filename.lower().endswith(".lpwave"):
        return JSONResponse({"ok": False, "error": "Only .lpwave files are accepted."}, status_code=400)

    src_path = os.path.join(OUTPUT_DIR, file.filename)
    with open(src_path, "wb") as f:
        f.write(await file.read())

    try:
        full_png, cropped_png = lpwave_to_cropped_contour(
            src_path, metric=metric, mag_n=mag_n, ang_n=ang_n,
            levels=levels, center_box_px=center_box_px, background=background,
            out_dir=OUTPUT_DIR
        )
        base = os.path.splitext(os.path.basename(src_path))[0]
        if return_type == "full":
            return _bytes_response(full_png, filename=f"{base}_full.png")
        elif return_type == "cropped":
            return _bytes_response(cropped_png, filename=f"{base}_cropped.png")
        else:
            return _zip_response(
                {f"{base}_full.png": full_png, f"{base}_cropped.png": cropped_png},
                zip_name=f"{base}_contours.zip"
            )
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

# ----------------- API: 純圖片補全 -----------------
@app.post("/complete-image")
async def complete_image(
    image: UploadFile = File(...),
    mask_size: int = Form(100),
    mc_samples: int = Form(30),
    which: str = Form("mean"),
    model_type: str = Form("transformer")
):
    if (GEN_TRF is None) and (GEN_GAN is None):
        return JSONResponse({"ok": False, "error": "No generator loaded (both GAN and Transformer missing)."}, status_code=503)

    img_pil = Image.open(image.file).convert("RGB")

    try:
        result = run_inpaint(
            img_pil,
            model_type=model_type,
            mask_size=mask_size,
            mc_samples=mc_samples,
            save_dir=OUTPUT_DIR
        )
        base = os.path.splitext(image.filename or "image")[0]

        if which == "all":
            metrics_json = os.path.join(OUTPUT_DIR, f"{base}_metrics.json")
            with open(metrics_json, "w", encoding="utf-8") as f:
                json.dump(result["metrics"], f, ensure_ascii=False, indent=2)
            return _zip_response(
                {
                    f"{base}_masked.png":     result["masked"],
                    f"{base}_inpaint.png":    result["mean"],
                    f"{base}_uncert.png":     result["uncertainty"],
                    f"{base}_residual.png":   result["residual"],
                    f"{base}_metrics.json":   metrics_json,
                },
                zip_name=f"{base}_inpaint_bundle.zip"
            )
        else:
            key_map = {"mean": "mean", "masked": "masked", "uncertainty": "uncertainty", "residual": "residual"}
            if which not in key_map:
                return JSONResponse({"ok": False, "error": f"invalid 'which': {which}"}, status_code=400)
            path = result[key_map[which]]
            filename = f"{base}_{which}.png"
            return _bytes_response(path, filename=filename)

    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

# ----------------- 互動頁輔助（畫 LUT/值域與互動） -----------------
def _build_cmap_lut_256(name: str) -> list:
    """回傳 256 階色表 [[r,g,b],...]，r/g/b ∈ [0,255] 的整數。"""
    cmap = cm.get_cmap(name)
    xs = np.linspace(0, 1, 256)
    lut = (np.array([cmap(x)[:3] for x in xs]) * 255.0).round().astype(np.uint8).tolist()
    return lut

def _downsample_values(values: np.ndarray, max_side: int = 512) -> np.ndarray:
    """把 NxN 的 values（含 NaN）縮到不超過 max_side 的大小，用最近鄰（快且保 NaN）。"""
    H, W = values.shape
    scale = max(H, W) / float(max_side)
    if scale <= 1.0:
        return values
    newH, newW = int(round(H/scale)), int(round(W/scale))
    yi = (np.linspace(0, H-1, newH)).round().astype(int)
    xi = (np.linspace(0, W-1, newW)).round().astype(int)
    return values[yi][:, xi]

def _values_to_json_friendly(values: np.ndarray) -> list:
    """把 2D float (含 NaN) 轉為 list[list[float|None]]，NaN→None 方便 JSON。"""
    vals = values.tolist()
    for r in range(len(vals)):
        vals[r] = [(None if (v is None or (isinstance(v, float) and (v != v))) else float(v)) for v in vals[r]]
    return vals

def _render_interactive_html(
    title: str,
    values: np.ndarray,
    cmap_name: str,
    z0: float = 50.0,
    dpi_used: int = 256,
    padding_inch: float = 0,
) -> HTMLResponse:
    V = _downsample_values(values)
    finite = np.isfinite(V)
    vmin = float(np.nanmin(V)) if finite.any() else 0.0
    vmax = float(np.nanmax(V)) if finite.any() else 1.0

    V_json = json.dumps(_values_to_json_friendly(V))   # NaN -> null
    LUT_json = json.dumps(_build_cmap_lut_256(cmap_name))

    html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; margin: 20px; }}
    #wrap {{ display:flex; gap:20px; align-items:flex-start; }}
    #canvas {{ border:1px solid #ccc; image-rendering: pixelated; }}
    #panel {{ min-width: 256px; }}
    .row {{ margin: 6px 0; }}
    code {{ background:#f6f8fa; padding:0px 0px; border-radius:4px; }}
  </style>
</head>
<body>
  <h2>{title}</h2>
  <div id="wrap">
    <canvas id="canvas"></canvas>
    <div id="panel">
      <div class="row">Move your mouse over the chart 👇</div>
      <div class="row">Γ = <code id="gamma">(0.000, 0.000)</code></div>
      <div class="row">|Γ| = <code id="rho">0.000</code>, ∠Γ = <code id="ang">0.0°</code></div>
      <div class="row">Z (Ω) = <code id="z">—</code> (Z₀ = {z0:g} Ω)</div>
      <div class="row">Value = <code id="val">—</code></div>
    </div>
  </div>

<script>
const VALUES = {V_json};
const LUT = {LUT_json};
const VMIN = {vmin};
const VMAX = {vmax};
const Z0 = {z0};
const DPI = {dpi_used};
const PADDING_INCH = {padding_inch};

const H = VALUES.length;
const W = VALUES[0].length;
const N = Math.min(H, W);
const cx = Math.floor(W/2), cy = Math.floor(H/2);

function estimateRadiusPx(vals) {{
  const maxR = Math.floor(N / 2);
  let rMax = 0;
  const steps = 360;

  for (let a = 0; a < steps; a++) {{
    const rad = (a * Math.PI) / 180;
    let lastValid = 0;

    for (let r = 0; r < maxR; r++) {{
      const x = Math.round(cx + r * Math.cos(rad));
      const y = Math.round(cy - r * Math.sin(rad));

      // 超出邊界則結束
      if (x < 0 || y < 0 || x >= W || y >= H) break;

      const v = vals[y][x];

      // 若該點是有效值（非 null / 非 NaN）
      if (v !== null && !Number.isNaN(v)) {{
        lastValid = r; // 更新此角度最後的有效半徑
      }}
    }}

    // 更新所有角度中最大的半徑
    rMax = Math.max(rMax, lastValid);
  }}

  return Math.max(rMax, 0);
}}


const paddingPx = PADDING_INCH * DPI;
const radiusAuto = estimateRadiusPx(VALUES);
const radiusPx = Math.max(radiusAuto - paddingPx, 0);

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d', {{ willReadFrequently: true }});
canvas.width = W;
canvas.height = H;

const imgData = ctx.createImageData(W, H);
const data = imgData.data;
for (let y = 0; y < H; y++) {{
  for (let x = 0; x < W; x++) {{
    const idx = (y*W + x)*4;
    const v = VALUES[y][x];
    if (v === null || Number.isNaN(v)) {{
      data[idx+0] = 255;
      data[idx+1] = 255;
      data[idx+2] = 255;
      data[idx+3] = 0;
      continue;
    }}
    let t = (v - VMIN) / (VMAX - VMIN);
    if (!Number.isFinite(t)) t = 0.0;
    t = Math.max(0, Math.min(1, t));
    const lutIdx = Math.floor(t * 255);
    const c = LUT[lutIdx];
    data[idx+0] = c[0];
    data[idx+1] = c[1];
    data[idx+2] = c[2];
    data[idx+3] = 255;
  }}
}}
ctx.putImageData(imgData, 0, 0);

const elGamma = document.getElementById('gamma');
const elRho   = document.getElementById('rho');
const elAng   = document.getElementById('ang');
const elZ     = document.getElementById('z');
const elVal   = document.getElementById('val');

function toFixed(n, k) {{ return Number.isFinite(n) ? n.toFixed(k) : "—"; }}

canvas.addEventListener('mousemove', (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor((ev.clientX - rect.left) * (canvas.width  / rect.width));
  const y = Math.floor((ev.clientY - rect.top)  * (canvas.height / rect.height));
  if (x < 0 || x >= W || y < 0 || y >= H) return;

  const dx = x - cx;
  const dy = y - cy;
  const r = Math.sqrt(dx*dx + dy*dy);

  if (r > radiusPx) {{
    elGamma.textContent = "(—, —)";
    elRho.textContent   = "—";
    elAng.textContent   = "—";
    elZ.textContent     = "—";
    elVal.textContent   = "—";
    return;
  }}

  const Re = dx / radiusPx;
  const Im = -(dy / radiusPx);
  const rho = Math.sqrt(Re*Re + Im*Im);
  const ang = Math.atan2(Im, Re) * 180/Math.PI;

  const denom = (1 - Re)*(1 - Re) + (Im*Im);
  let Zr = NaN, Zi = NaN;
  if (denom > 1e-12) {{
    Zr = Z0 * ( (1 + Re)*(1 - Re) + (Im*Im) ) / denom;
    Zi = Z0 * ( 2*Im ) / denom;
  }}

  const v = VALUES[y][x];
  elGamma.textContent = "(" + toFixed(Re,3) + ", " + toFixed(Im,3) + ")";
  elRho.textContent   = toFixed(rho, 3);
  elAng.textContent   = toFixed(ang, 1) + "°";
  elZ.textContent     = (Number.isFinite(Zr) && Number.isFinite(Zi)) ? (toFixed(Zr,2) + " + j" + toFixed(Zi,2)) : "—";
  elVal.textContent   = (v == null || Number.isNaN(v)) ? "—" : toFixed(v, 3);
}});
</script>
</body>
</html>
"""
    return HTMLResponse(content=html)


def _render_interactive_html_multi(
    title: str,
    layers: list,         # [{name, values(np2D), cmap(str), alpha(float), vmin, vmax}, ...]
    z0: float = 50.0,
    dpi_used: int = 256,
    padding_inch: float = 0,
) -> HTMLResponse:
    # 先把資料整理成 JSON-friendly
    serial_layers = []
    for L in layers:
        V = _downsample_values(L["values"])
        finite = np.isfinite(V)
        vmin = float(np.nanmin(V)) if finite.any() else (L.get("vmin", 0.0))
        vmax = float(np.nanmax(V)) if finite.any() else (L.get("vmax", 1.0))
        serial_layers.append({
            "name": L["name"],
            "values": _values_to_json_friendly(V),            # list[list[float|None]]
            "lut": _build_cmap_lut_256(L.get("cmap", "jet")), # [[r,g,b],...]
            "vmin": vmin,
            "vmax": vmax,
            "alpha": float(L.get("alpha", 0.6)),
        })

    LAYERS_JSON = json.dumps(serial_layers)

    html = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8" />
      <title>{title}</title>
      <style>
        body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; margin: 20px; }}
        #wrap {{ display:flex; gap:20px; align-items:flex-start; }}
        #canvas {{ border:1px solid #ccc; image-rendering: pixelated; }}
        #panel {{ min-width: 340px; }}
        .row {{ margin: 6px 0; }}
        .layer-item {{ margin: 6px 0; padding:6px; border:1px solid #eee; border-radius:6px; }}
        .vrow {{ display:flex; justify-content:space-between; padding:2px 0; }}
        .dim  {{ opacity: .5; }}
        code {{ background:#f6f8fa; padding:0px 2px; border-radius:4px; }}
        input[type=range] {{ width: 160px; }}
        .muted {{ color:#888; }}
      </style>
    </head>
    <body>
      <h2>{title}</h2>
      <div id="wrap">
        <canvas id="canvas"></canvas>
        <div id="panel">
          <div class="row"><b>Active layer</b>（游標讀值來源）：<span id="active-name">—</span></div>
          <div class="row">Γ = <code id="gamma">(0.000, 0.000)</code></div>
          <div class="row">|Γ| = <code id="rho">0.000</code>, ∠Γ = <code id="ang">0.0°</code></div>
          <div class="row">Z (Ω) = <code id="z">—</code> (Z₀ = {z0:g} Ω)</div>
          <div class="row"><b>Values at cursor</b>（所有圖層）</div>
          <div id="vals-list" class="row"></div>
          <hr/>
          <div class="row"><b>Layers</b></div>
          <div id="layers"></div>
        </div>
      </div>

    <script>
    const Z0 = {z0};
    const DPI = {dpi_used};
    const PADDING_INCH = {padding_inch};
    const LAYERS = {LAYERS_JSON};  // [{{name, values, lut, vmin, vmax, alpha}},...]

    const H = LAYERS[0].values.length;
    const W = LAYERS[0].values[0].length;
    const N = Math.min(H, W);
    const cx = Math.floor(W/2), cy = Math.floor(H/2);

    // 主畫布
    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d', {{ willReadFrequently: true }});
    canvas.width = W; canvas.height = H;

    // 預渲染每層
    for (const L of LAYERS) {{
      const cvs = document.createElement('canvas');
      cvs.width = W; cvs.height = H;
      const c2d = cvs.getContext('2d', {{ willReadFrequently: true }});
      const imgData = c2d.createImageData(W, H);
      const data = imgData.data;
      const vals = L.values, lut = L.lut, vmin=L.vmin, vmax=L.vmax;
      for (let y=0; y<H; y++) {{
        for (let x=0; x<W; x++) {{
          const idx = (y*W + x)*4;
          const v = vals[y][x];
          if (v === null || Number.isNaN(v)) {{ data[idx+3]=0; continue; }}
          let t = (v - vmin) / (vmax - vmin);
          if (!Number.isFinite(t)) t = 0; t = Math.max(0, Math.min(1, t));
          const c = lut[Math.floor(t*255)];
          data[idx+0]=c[0]; data[idx+1]=c[1]; data[idx+2]=c[2]; data[idx+3]=255;
        }}
      }}
      c2d.putImageData(imgData, 0, 0);
      L.canvas = cvs;
      L.visible = true;
    }}

    // 半徑：任一層有值即有效
    function estimateRadiusPxByAnyLayer() {{
      const maxR = Math.floor(N/2); let rMax = 0; const steps = 360;
      function validAt(x,y) {{
        if (x<0||y<0||x>=W||y>=H) return false;
        for (const L of LAYERS) {{ const v = L.values[y][x]; if (v!==null && !Number.isNaN(v)) return true; }}
        return false;
      }}
      for (let a=0; a<steps; a++) {{
        const rad = (a*Math.PI)/180; let lastValid = 0;
        for (let r=0; r<maxR; r++) {{
          const x = Math.round(cx + r*Math.cos(rad));
          const y = Math.round(cy - r*Math.sin(rad));
          if (!validAt(x,y)) continue;
          lastValid = r;
        }}
        rMax = Math.max(rMax, lastValid);
      }}
      return Math.max(rMax, 0);
    }}
    const paddingPx = PADDING_INCH * DPI;
    const radiusPx = Math.max(estimateRadiusPxByAnyLayer() - paddingPx, 0);

    // 圖層控制
    const layersDiv = document.getElementById('layers');
    let activeIdx = 0;
    document.getElementById('active-name').innerText = LAYERS[activeIdx].name;

    LAYERS.forEach((L, idx) => {{
      const box = document.createElement('div');
      box.className = 'layer-item';
      box.innerHTML = `
        <div>
          <label><input type="checkbox" data-idx="${{idx}}" class="vis" checked> 顯示</label>
          &nbsp;<label><input type="radio" name="active" data-idx="${{idx}}" ${{idx===0?'checked':''}}> 讀數來源</label>
        </div>
        <div><b>${{L.name}}</b></div>
        <div>透明度：<input type="range" min="0" max="1" step="0.05" value="${{L.alpha}}" data-idx="${{idx}}" class="alpha"> 
             <span id="alpha-${{idx}}">${{L.alpha.toFixed(2)}}</span></div>
      `;
      layersDiv.appendChild(box);
    }});

    layersDiv.addEventListener('change', (ev) => {{
      const el = ev.target;
      if (el.classList.contains('vis')) {{
        const i = parseInt(el.getAttribute('data-idx')); LAYERS[i].visible = el.checked; renderAll(); refreshValuesAtLast();
      }} else if (el.classList.contains('alpha')) {{
        const i = parseInt(el.getAttribute('data-idx')); const v = parseFloat(el.value);
        LAYERS[i].alpha = v;
        document.getElementById('alpha-'+i).innerText = v.toFixed(2);
        renderAll();
      }} else if (el.getAttribute('name') === 'active') {{
        activeIdx = parseInt(el.getAttribute('data-idx'));
        document.getElementById('active-name').innerText = LAYERS[activeIdx].name;
        refreshValuesAtLast();
      }}
    }});

    // 合成
    function renderAll() {{
      ctx.clearRect(0,0,W,H);
      for (const L of LAYERS) {{
        if (!L.visible) continue;
        ctx.globalAlpha = Math.max(0, Math.min(1, L.alpha || 1));
        ctx.drawImage(L.canvas, 0, 0);
      }}
      ctx.globalAlpha = 1;
    }}
    renderAll();

    // 讀值顯示（所有層）
    const valsDiv = document.getElementById('vals-list');
    const elGamma = document.getElementById('gamma');
    const elRho   = document.getElementById('rho');
    const elAng   = document.getElementById('ang');
    const elZ     = document.getElementById('z');
    function toFixed(n,k) {{ return Number.isFinite(n) ? n.toFixed(k) : "—"; }}
    function fmt(v) {{ return (v==null||Number.isNaN(v)) ? "—" : toFixed(v,3); }}

    let lastXY = null;
    function refreshValuesAt(x,y, inside) {{
      // 右側多層值列表
      const rows = LAYERS.map((L,i) => {{
        const v = (inside ? (L.values[y] ? L.values[y][x] : null) : null);
        const cls = (L.visible ? "" : "dim");
        return `<div class="vrow ${{cls}}"><span>${{L.name}}</span><code>${{fmt(v)}}</code></div>`;
      }}).join("");
      valsDiv.innerHTML = rows;
    }}
    function refreshValuesAtLast() {{
      if (!lastXY) return; const [x,y,inside]=lastXY; refreshValuesAt(x,y,inside);
    }}

    canvas.addEventListener('mousemove', (ev) => {{
      const rect = canvas.getBoundingClientRect();
      const x = Math.floor((ev.clientX - rect.left) * (canvas.width/rect.width));
      const y = Math.floor((ev.clientY - rect.top)  * (canvas.height/rect.height));
      if (x<0||x>=W||y<0||y>=H) return;

      const dx = x - cx, dy = y - cy;
      const r = Math.sqrt(dx*dx + dy*dy);
      const inside = (r <= radiusPx);
      lastXY = [x,y,inside];

      if (!inside) {{
        elGamma.textContent="(—, —)"; elRho.textContent="—"; elAng.textContent="—"; elZ.textContent="—";
        refreshValuesAt(x,y,false);
        return;
      }}

      const Re = dx / radiusPx;
      const Im = -(dy / radiusPx);
      const rho = Math.sqrt(Re*Re + Im*Im);
      const ang = Math.atan2(Im, Re) * 180/Math.PI;

      const denom = (1 - Re)*(1 - Re) + (Im*Im);
      let Zr=NaN, Zi=NaN;
      if (denom > 1e-12) {{
        Zr = Z0 * ( (1+Re)*(1-Re) + (Im*Im) ) / denom;
        Zi = Z0 * ( 2*Im ) / denom;
      }}

      elGamma.textContent = "(" + toFixed(Re,3) + ", " + toFixed(Im,3) + ")";
      elRho.textContent   = toFixed(rho,3);
      elAng.textContent   = toFixed(ang,1) + "°";
      elZ.textContent     = (Number.isFinite(Zr)&&Number.isFinite(Zi)) ? (toFixed(Zr,2)+" + j"+toFixed(Zi,2)) : "—";

      refreshValuesAt(x,y,true);
    }});
    </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)

# ----------------- API: LPwave → 互動頁（滑鼠顯示 Γ、Z、Value） -----------------
@app.post("/interactive-lpwave")
async def interactive_lpwave(
    file: UploadFile = File(...),
    metrics: str = Form("PAEffWaves[%]"),
    mask_size: int = Form(100),
    mc_samples: int = Form(30),
    use_inpaint: str = Form("yes"),
    z0: float = Form(50.0),
    model_type: str = Form("transformer"),
    alpha: float = Form(0.6),   # 預設透明度
):
    # 檔名檢查
    if not file.filename or not file.filename.lower().endswith(".lpwave"):
        return JSONResponse({"ok": False, "error": "Only .lpwave files are accepted."}, status_code=400)

    lp_path = os.path.join(OUTPUT_DIR, file.filename)
    with open(lp_path, "wb") as f:
        f.write(await file.read())

    try:
        # 1) 解析 metrics 清單
        metric_list = [m.strip() for m in (metrics or "").split(",") if m.strip()]
        if not metric_list:
            return JSONResponse({"ok": False, "error": "No metrics provided."}, status_code=400)

        # 2) 逐一處理每個 metric：建參考、（可選）補全、擬合 colormap、反推 values
        layers = []
        for metric in metric_list:
            print(metric)
            lpwave = build_known_from_lpwave(
                lp_path, metric=metric, k_samples=32, mag_n=100, ang_n=200, levels=15,
                dpi=256, figsize_inch=2.56, out_dir=OUTPUT_DIR
            )
            ref_png = lpwave["ref_png"]
            known   = lpwave["known"]

            src_png = ref_png
            if use_inpaint.lower() == "yes" and (GEN_TRF is not None or GEN_GAN is not None):
                result = run_inpaint(
                    Image.open(ref_png).convert("RGB"),
                    model_type=model_type,
                    mask_size=mask_size,
                    mc_samples=min(mc_samples, 15),
                    save_dir=OUTPUT_DIR
                )
                src_png = result["mean"]

            mapping = fit_color_value_mapping_jet_from_lpwave(ref_png, known)
            _, _, grid_v, _ = reconstruct_value_field_from_image(src_png, mapping)

            # 準備進 HTML 的層資料
            layers.append({
                "name": metric,
                "values": grid_v,          # numpy 2D
                "cmap": mapping["cmap"],   # e.g. 'jet'
                "alpha": float(alpha),     # 預設透明度（前端可調）
                # 可選：你也可以把 vmin/vmax 固定 0~100 或計算後帶到前端
                "vmin": float(np.nanmin(grid_v)) if np.isfinite(grid_v).any() else 0.0,
                "vmax": float(np.nanmax(grid_v)) if np.isfinite(grid_v).any() else 1.0,
            })

        # 3) 多層互動頁
        title = f"Interactive Smith Contour — {os.path.basename(lp_path)}"
        return _render_interactive_html_multi(title, layers, z0=z0)

    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)

# ----------------- 入口 -----------------
if __name__ == "__main__":
    # uvicorn app:app --host 0.0.0.0 --port 8000 --reload
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
