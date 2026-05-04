# app.py
# ============================================================
# Cane Row & Gap Streamlit App + Polygon Clip (QGIS-like)
# - Kanvas polygon di atas gambar asli sebagai latar
# - Clip raster by mask (hanya piksel di dalam poligon, luar = NoData)
# - Ukuran raster dipangkas ke bbox poligon, transform ikut disesuaikan
# - Tombol ekspor: overlay PNG, CSV gap, GeoJSON, Shapefile (ZIP)
# ============================================================

import os, io, math, json, warnings, time, tempfile, base64
from datetime import timedelta
from typing import Optional, List, Tuple
import zipfile, glob

import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams["agg.path.chunksize"] = 20000
from PIL import Image, ImageDraw, Image as PILImage, ImageFile
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

import streamlit as st
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from affine import Affine
from rasterio.errors import NotGeoreferencedWarning
from shapely.geometry import Polygon
from shapely.geometry import mapping as shp_mapping
import geopandas as gpd
import cv2

# Rasterio untuk clip-by-mask (QGIS-like)
import rasterio
from rasterio.mask import mask as rio_mask

# -----------------------------------------------------------------
# Patch kompatibilitas image_to_url/_image_to_url → data:URI
# agar streamlit_drawable_canvas aman di berbagai versi Streamlit
# -----------------------------------------------------------------
def _image_to_url_shim(
    image,
    width: Optional[int] = None,
    clamp: bool = False,
    channels: str = "RGB",
    output_format: str = "PNG",
    image_id: Optional[str] = None,
    *args, **kwargs,
):
    from PIL import Image as _PILImage
    import numpy as _np
    if isinstance(image, _np.ndarray):
        arr = image
        if arr.dtype != _np.uint8:
            arr = _np.clip(arr, 0, 255).astype(_np.uint8)
        if arr.ndim == 2:
            arr = _np.stack([arr]*3, axis=-1)
        if str(channels).upper() == "BGR" and arr.shape[-1] >= 3:
            arr = arr[..., ::-1]
        pil = _PILImage.fromarray(arr[..., :3])
    elif isinstance(image, _PILImage.Image):
        pil = image.convert("RGB")
    else:
        pil = _PILImage.open(image).convert("RGB")

    if isinstance(width, (int, float)) and width and pil.width > int(width):
        s = float(width) / float(pil.width)
        pil = pil.resize((int(width), max(1, int(round(pil.height * s)))), _PILImage.Resampling.LANCZOS)

    buf = io.BytesIO()
    fmt = str(output_format or "PNG").upper()
    if fmt not in ("PNG", "JPEG", "JPG", "WEBP"):
        fmt = "PNG"
    pil.save(buf, format="JPEG" if fmt == "JPG" else fmt)
    data = buf.getvalue()
    mime = f"image/{'jpeg' if fmt in ('JPG','JPEG') else fmt.lower()}"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"

try:
    from streamlit.elements import image as _st_image_mod
    setattr(_st_image_mod, "image_to_url", _image_to_url_shim)
    setattr(_st_image_mod, "_image_to_url", _image_to_url_shim)
except Exception:
    pass

# Kanvas polygon
CANVAS_AVAILABLE = True
try:
    from streamlit_drawable_canvas import st_canvas
except Exception:
    CANVAS_AVAILABLE = False

# ---------------------------
# Util umum
# ---------------------------
st.set_page_config(page_title="CaneGap — Aplikasi Deteksi Kekosongan Barisan Tebu Berbasis Citra UAV", page_icon="🌾", layout="wide")
st.title("🌾 CaneGap — Aplikasi Deteksi Kekosongan Barisan Tebu Berbasis Citra UAV")
st.caption("Polygon clip → Image Loading → Tiling → Indeks Vegetasi RGB (ExG/ExGR) →"
+"Segmentasi Kanopi (K-Means/Otsu) → Estimasi Orientasi Baris + Rotasi Horizontal → Deteksi Pusat Baris → Sinyal Kerapatan & Deteksi Gap →"
+"Rotasi Balik Rows & Gaps + Mosaik → Dissolve Rows & Gaps → Visualisasi & Ekspor Akhir.")

def save_uploaded_temp(file) -> str:
    temp_dir = tempfile.mkdtemp(prefix="cane_app_")
    path = os.path.join(temp_dir, file.name)
    with open(path, "wb") as f:
        f.write(file.getbuffer())
    return path

def load_rgb(img_path: str) -> np.ndarray:
    with Image.open(img_path) as im:
        return np.array(im.convert("RGB"))

def downscale_for_plot(arr, max_side=2000):
    if arr.ndim == 2:
        im = Image.fromarray(arr)
    else:
        im = Image.fromarray(arr.astype(np.uint8))
    h, w = im.size[1], im.size[0]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1.0:
        im = im.resize((max(1,int(w*scale)), max(1,int(h*scale))), Image.Resampling.BILINEAR)
    return np.array(im)

def downscale_mask_for_plot(mask, max_side=1200):
    m = np.asarray(mask)
    if m.dtype != np.uint8:
        m = (m > 0).astype(np.uint8)
    im = Image.fromarray(m * 255, mode="L")
    h, w = im.size[1], im.size[0]
    scale = min(1.0, float(max_side) / max(h, w))
    if scale < 1.0:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.NEAREST)
    return np.array(im)

# --- Tambahan: pembaca GeoTIFF → RGB8 untuk latar kanvas ---
def percent_stretch_u8(band: np.ndarray) -> np.ndarray:
    z = band.astype(np.float32)
    m = np.isfinite(z)
    if not m.any():
        return np.zeros_like(z, dtype=np.uint8)
    lo, hi = np.percentile(z[m], 2), np.percentile(z[m], 98)
    if hi <= lo:
        hi = lo + 1.0
    out = (z - lo) / (hi - lo)
    out = np.clip(out, 0, 1)
    return (out * 255).astype(np.uint8)

def tiff_to_rgb8_preview(path: str, max_width: int = 1600) -> Tuple[Image.Image, Tuple[int,int], Tuple[int,int]]:
    """Baca GeoTIFF sebagai RGB8 untuk latar kanvas. Return PIL RGB, (Wc,Hc) canvas, (W,H) asli."""
    with rasterio.open(path) as ds:
        H, W = ds.height, ds.width
        if ds.count >= 3:
            r = ds.read(1); g = ds.read(2); b = ds.read(3)
            r8, g8, b8 = percent_stretch_u8(r), percent_stretch_u8(g), percent_stretch_u8(b)
            rgb = np.dstack([r8, g8, b8])
        else:
            x = ds.read(1)
            x8 = percent_stretch_u8(x)
            rgb = np.dstack([x8, x8, x8])
    pil = Image.fromarray(rgb, mode="RGB")
    if pil.width > max_width:
        s = max_width / float(pil.width)
        pil = pil.resize((max_width, max(1, int(round(pil.height * s)))), Image.Resampling.LANCZOS)
    return pil, pil.size, (W, H)

def _compute_edges(N, block=400):
    edges = [0]
    while edges[-1] + block < N:
        edges.append(edges[-1] + block)
    return edges

def ensure_grid_no_merge(rgb, block=400, out_dir="data"):
    H, W = rgb.shape[:2]
    xs = _compute_edges(W, block)
    ys = _compute_edges(H, block)
    recs = []
    tid = 0
    os.makedirs(out_dir, exist_ok=True)
    for r, y0 in enumerate(ys):
        y1 = ys[r+1] if r+1 < len(ys) else H
        for c, x0 in enumerate(xs):
            x1 = xs[c+1] if c+1 < len(xs) else W
            path = os.path.join(out_dir, f"tile_r{r:02d}_c{c:02d}_id{tid:03d}.png")
            if not os.path.exists(path):
                Image.fromarray(rgb[y0:y1, x0:x1]).save(path)
            recs.append({"tile_id": tid, "row": r, "col": c, "y0": y0, "y1": y1, "x0": x0, "x1": x1, "path": path})
            tid += 1
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out_dir, "index_tiles.csv"), index=False)
    return df, ys, xs

def robust_minmax(arr, mask=None):
    a = arr if mask is None else arr[mask.astype(bool)]
    a = a[np.isfinite(a)]
    if a.size < 10:
        lo, hi = np.nanmin(arr), np.nanmax(arr)
    else:
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    den = (hi - lo) if (hi - lo) > 1e-6 else 1.0
    out = (arr - lo) / den
    return np.clip(out, 0, 1).astype(np.float32)

def exg_compute_rgb_indices(rgb_uint8, valid_mask=None):
    img = rgb_uint8.astype(np.float32)/255.0
    R,G,B = img[...,0], img[...,1], img[...,2]
    s = R+G+B+1e-6
    r,g,b = R/s, G/s, B/s
    ExG   = 2*G - R - B
    ExGn  = robust_minmax(ExG, valid_mask)
    return ExGn, r, g, b

def exgr_compute_rgb_indices(rgb_uint8, valid_mask=None):
    img = rgb_uint8.astype(np.float32)/255.0
    R,G,B = img[...,0], img[...,1], img[...,2]
    s = R+G+B+1e-6
    r,g,b = R/s, G/s, B/s
    ExG   = 3*G - 2.4*R - B
    ExGn  = robust_minmax(ExG, valid_mask)
    return ExGn, r, g, b

def estimate_exg_lo_hi(rgb_uint8, target_samples=2_000_000):
    H, W = rgb_uint8.shape[:2]
    N = H * W
    if N <= target_samples:
        samp = rgb_uint8
    else:
        stride = int(max(1, round(math.sqrt(N / float(target_samples)))))
        samp = rgb_uint8[::stride, ::stride, :]
    R = samp[...,0].astype(np.float32)
    G = samp[...,1].astype(np.float32)
    B = samp[...,2].astype(np.float32)
    exg = 2*G - R - B
    lo = float(np.percentile(exg, 1))
    hi = float(np.percentile(exg, 99))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return lo, hi, 1

def estimate_exgr_lo_hi(rgb_uint8, target_samples=2_000_000):
    H, W = rgb_uint8.shape[:2]
    N = H * W
    if N <= target_samples:
        samp = rgb_uint8
    else:
        stride = int(max(1, round(math.sqrt(N / float(target_samples)))))
        samp = rgb_uint8[::stride, ::stride, :]
    R = samp[...,0].astype(np.float32)
    G = samp[...,1].astype(np.float32)
    B = samp[...,2].astype(np.float32)
    exg = 3*G - 2.4*R - B
    lo = float(np.percentile(exg, 1))
    hi = float(np.percentile(exg, 99))
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return lo, hi, 1

def exg_norm_tile(sub_rgb_uint8, lo, hi):
    R = sub_rgb_uint8[...,0].astype(np.float32)
    G = sub_rgb_uint8[...,1].astype(np.float32)
    B = sub_rgb_uint8[...,2].astype(np.float32)
    exg = 2*G - R - B
    den = float(hi - lo) if (hi - lo) > 1e-6 else 1.0
    out = (exg - lo) / den
    return np.clip(out, 0, 1).astype(np.float32)

def exgr_norm_tile(sub_rgb_uint8, lo, hi):
    R = sub_rgb_uint8[...,0].astype(np.float32)
    G = sub_rgb_uint8[...,1].astype(np.float32)
    B = sub_rgb_uint8[...,2].astype(np.float32)
    exg = 3*G - 2.4*R - B
    den = float(hi - lo) if (hi - lo) > 1e-6 else 1.0
    out = (exg - lo) / den
    return np.clip(out, 0, 1).astype(np.float32)

def otsu01(a01, mask=None):
    z = np.asarray(a01, dtype=np.float32)
    if mask is not None:
        z = z[np.asarray(mask, dtype=bool)]
    z = z[np.isfinite(z)]
    if z.size < 2: return 0.5
    z = np.clip(z, 0, 1)
    if z.min() >= z.max(): return float(z.mean())
    h,e = np.histogram(z, bins=256, range=(0,1))
    p = h.astype(np.float64); s = p.sum()
    if s == 0: return 0.5
    p /= s
    w = np.cumsum(p); bins = (e[:-1]+e[1:])/2.0
    mu = np.cumsum(p*bins); mu_t = mu[-1]
    den = w*(1-w)
    with np.errstate(invalid="ignore", divide="ignore"):
        sb2 = (mu_t*w - mu)**2 / den
    if not np.isfinite(sb2).any():
        return float(np.median(z))
    return float(bins[int(np.nanargmax(sb2))])

def exg_kmeans_veg_mask(sub_rgb_uint8, k=2, sample_px=200_000, min_keep=0, valid_mask=None):
    H, W = sub_rgb_uint8.shape[:2]
    ExGn, r, g, b = exg_compute_rgb_indices(sub_rgb_uint8)
    F = np.stack([ExGn, r, g, b], axis=-1).reshape(-1, 4).astype(np.float32)

    N = F.shape[0]
    if N > sample_px:
        idx = np.random.choice(N, sample_px, replace=False)
        F_s = F[idx]
    else:
        F_s = F

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _compact, labels_s, centers = cv2.kmeans(F_s, K=k, bestLabels=None,
                                             criteria=criteria, attempts=3,
                                             flags=cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(np.float32)

    veg_cid = int(np.argmax(centers[:, 0]))

    dist = np.empty((N, k), dtype=np.float32)
    for j in range(k):
        d = F - centers[j]
        dist[:, j] = np.einsum('ij,ij->i', d, d)
    lbl = np.argmin(dist, axis=1).astype(np.int32)

    mask = (lbl.reshape(H, W) == veg_cid)
    if valid_mask is not None:
        mask = mask & valid_mask.astype(bool)

    if min_keep > 0:
        lab, n = ndi.label(mask)
        if n:
            sizes = ndi.sum(np.ones_like(mask), lab, index=np.arange(1, n+1))
            keep = np.zeros(n+1, dtype=bool); keep[1:][sizes >= min_keep] = True
            mask = keep[lab]

    return mask.astype(np.uint8), centers

def exgr_kmeans_veg_mask(sub_rgb_uint8, k=2, sample_px=200_000, min_keep=0, valid_mask=None):
    H, W = sub_rgb_uint8.shape[:2]
    ExGn, r, g, b = exgr_compute_rgb_indices(sub_rgb_uint8)
    F = np.stack([ExGn, r, g, b], axis=-1).reshape(-1, 4).astype(np.float32)

    N = F.shape[0]
    if N > sample_px:
        idx = np.random.choice(N, sample_px, replace=False)
        F_s = F[idx]
    else:
        F_s = F

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    _compact, labels_s, centers = cv2.kmeans(F_s, K=k, bestLabels=None,
                                             criteria=criteria, attempts=3,
                                             flags=cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(np.float32)
    veg_cid = int(np.argmax(centers[:, 0]))

    dist = np.empty((N, k), dtype=np.float32)
    for j in range(k):
        d = F - centers[j]
        dist[:, j] = np.einsum('ij,ij->i', d, d)
    lbl = np.argmin(dist, axis=1).astype(np.int32)

    mask = (lbl.reshape(H, W) == veg_cid)
    if valid_mask is not None:
        mask = mask & valid_mask.astype(bool)

    if min_keep > 0:
        lab, n = ndi.label(mask)
        if n:
            sizes = ndi.sum(np.ones_like(mask), lab, index=np.arange(1, n+1))
            keep = np.zeros(n+1, dtype=bool); keep[1:][sizes >= min_keep] = True
            mask = keep[lab]

    return mask.astype(np.uint8), centers

def rotate_mask(mask, deg, reshape=True, order=0):
    return (ndi.rotate(mask.astype(np.uint8), deg, reshape=reshape, mode="nearest", order=order)>0).astype(np.uint8)

def rotate_img(img, deg, reshape=True, order=1):
    return ndi.rotate(img, deg, reshape=reshape, mode="nearest", order=order)

def to_u8_gray01(a): return (np.clip(a,0,1)*255).astype(np.uint8)

def sobel_edges(gray01):
    sx = ndi.sobel(gray01, axis=1, mode="reflect")
    sy = ndi.sobel(gray01, axis=0, mode="reflect")
    mag = np.hypot(sx, sy)
    return mag / (mag.max() + 1e-6), sx, sy

def radon_masked_energy(edge, mask, angles_deg):
    H0, W0 = edge.shape
    scale = max(H0, W0) / 256.0
    if scale > 1.0:
        f = int(np.ceil(scale))
        edge = edge[::f, ::f]
        mask = mask[::f, ::f]
    energies = np.zeros(len(angles_deg), dtype=np.float32)
    for i, th in enumerate(angles_deg):
        rot_e = ndi.rotate(edge, -th, reshape=False, mode="nearest", order=0)
        rot_m = ndi.rotate(mask.astype(np.uint8), -th, reshape=False, mode="nearest", order=0) > 0
        if not rot_m.any():
            energies[i] = 0.0
            continue
        proj = rot_e[:, rot_m.any(axis=0)].sum(axis=0)
        energies[i] = float(np.var(proj))
    return energies

def circ_mean_180(a_deg, w=None):
    θ = np.deg2rad(a_deg) * 2.0
    if w is None: w = np.ones_like(θ)
    z = (w * np.exp(1j * θ)).sum()
    ang = 0.5 * np.rad2deg(np.angle(z)) % 180.0
    return float(ang)

def grad_hist_orientation(sx, sy, mask, bins=180, sigma_smooth=2.0):
    mag = np.hypot(sx, sy)
    ang = np.rad2deg(np.arctan2(sy, sx)) % 180.0
    m = mag * (mask.astype(np.float32))
    hist = np.zeros(bins, dtype=np.float64)
    binw = 180.0 / bins
    idx = (ang / binw).astype(int) % bins
    np.add.at(hist, idx, m)
    ksize = int(6 * sigma_smooth + 1)
    kx = np.arange(ksize) - ksize // 2
    g = np.exp(-0.5 * (kx / sigma_smooth) ** 2); g /= g.sum()
    hist = np.convolve(np.r_[hist, hist, hist], g, mode="same")[bins:2*bins]
    p = np.argmax(hist)
    θg = p * binw + binw / 2.0
    θline = (θg + 90.0) % 180.0
    srt = np.sort(hist)[::-1]
    ratio = (srt[0] + 1e-9) / (srt[1] + 1e-9) if len(srt) > 1 else 1.0
    norm1 = srt[0] / (hist.sum() + 1e-9)
    return float(θline), float(ratio), float(norm1)

def estimate_theta_hybrid(tile_rgb, veg_mask, crop=30):
    gray = (0.2989 * tile_rgb[..., 0] + 0.5870 * tile_rgb[..., 1] + 0.1140 * tile_rgb[..., 2]) / 255.0
    edge, sx, sy = sobel_edges(gray)
    if min(edge.shape) > 2 * crop:
        sl = (slice(crop, -crop), slice(crop, -crop))
        edge = edge[sl]; veg_mask = veg_mask[sl]; sx = sx[sl]; sy = sy[sl]
    coarse = np.arange(0, 180, 2, dtype=np.float32)
    E = radon_masked_energy(edge, veg_mask, coarse)
    th_c = float(coarse[int(np.argmax(E))])
    fine = np.arange(th_c - 6, th_c + 6.01, 0.5, dtype=np.float32)
    Ef = radon_masked_energy(edge, veg_mask, fine)
    th_r = float(fine[int(np.argmax(Ef))])
    Ef_sorted = np.sort(Ef)[::-1]
    r_ratio = (Ef_sorted[0] + 1e-9) / ((Ef_sorted[1] if len(Ef_sorted) > 1 else 1e-6) + 1e-9)
    r_norm = Ef_sorted[0] / (Ef.sum() + 1e-9)
    th_g, g_ratio, g_norm = grad_hist_orientation(sx, sy, veg_mask, bins=180, sigma_smooth=2.0)
    r_conf = max(0.0, min(1.0, (r_ratio - 1.0) / 1.0)) * max(0.0, min(1.0, 5.0 * r_norm))
    g_conf = max(0.0, min(1.0, (g_ratio - 1.0) / 1.0)) * max(0.0, min(1.0, 5.0 * g_norm))
    if r_conf < 0.25 and g_conf >= 0.2: th_final = th_g
    elif g_conf < 0.25 and r_conf >= 0.2: th_final = th_r
    else: th_final = circ_mean_180(np.array([th_r, th_g]), w=np.array([r_conf + 1e-6, g_conf + 1e-6]))
    return float(th_final), float(r_ratio), float(r_norm), float(g_ratio), float(g_norm), edge

def angle_field_smooth(theta_map_deg):
    valid = ~np.isnan(theta_map_deg)
    θ = np.deg2rad(theta_map_deg[valid]); z = np.exp(1j * 2 * θ)
    Z = np.zeros_like(theta_map_deg, dtype=np.complex128); Z[:] = np.nan + 1j*np.nan; Z[valid] = z
    ker = np.array([[1,2,1],[2,4,2],[1,2,1]], dtype=np.float32); ker /= ker.sum()
    def conv_nan(a, k):
        m = ~np.isnan(a); a0 = np.where(m, a, 0.0)
        num = ndi.convolve(a0, k, mode="nearest"); den = ndi.convolve(m.astype(np.float32), k, mode="nearest")
        den = np.where(den==0, np.nan, den); return num/den
    Zs = conv_nan(Z.real, ker) + 1j*conv_nan(Z.imag, ker)
    θs = 0.5 * np.rad2deg(np.angle(Zs)) % 180.0
    out = theta_map_deg.copy(); out[valid] = θs[valid]; return out

def dewrap(a, b): return abs(((a - b + 90) % 180) - 90)

def build_bounds_merged(limit, block=400):
    if limit <= 0:
        return [(0, 0)]
    bounds = []
    y0 = 0
    while y0 < limit:
        y1 = min(y0 + block, limit)
        if y1 == limit and (y1 - y0) < block and len(bounds) > 0:
            y0_prev, y1_prev = bounds.pop()
            bounds.append((y0_prev, limit))
            break
        else:
            bounds.append((y0, y1)); y0 = y1
    if len(bounds) == 0:
        bounds = [(0, limit)]
    return bounds

def ensure_grid_merge(rgb, block=400):
    H2, W2 = rgb.shape[:2]
    y_bounds = build_bounds_merged(H2, block)
    x_bounds = build_bounds_merged(W2, block)
    recs = []; tid = 0
    for r, (y0, y1) in enumerate(y_bounds):
        for c, (x0, x1) in enumerate(x_bounds):
            recs.append({"tile_id": tid, "row": r, "col": c, "y0": int(y0), "y1": int(y1), "x0": int(x0), "x1": int(x1)})
            tid += 1
    return pd.DataFrame(recs), len(y_bounds), len(x_bounds)

def rotate_rgb(tile_rgb, rot_deg, reshape=True, order=1):
    return ndi.rotate(tile_rgb, rot_deg, reshape=reshape, mode="nearest", order=order)

def autocorr(x):
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return np.array([1.0], dtype=np.float32)
    x = x - x.mean()
    f = np.fft.rfft(x, n=2*len(x))
    p = f * np.conj(f)
    ac = np.fft.irfft(p)[:len(x)]
    if ac[0] != 0:
        ac /= ac[0]
    return ac

def detect_centers(mask_rot, min_spacing=8):
    prof = mask_rot.mean(axis=1).astype(np.float32)
    smooth = ndi.gaussian_filter1d(prof, sigma=3) if prof.size > 3 else prof
    ac = autocorr(smooth)
    idx, _ = find_peaks(ac, distance=min_spacing)
    idx = idx[idx > 0]
    sp = float(idx[0]) if len(idx) else np.nan
    dist = max(1, int(0.6*sp)) if np.isfinite(sp) and sp > 0 else max(1, min(mask_rot.shape[0]//6, 40))
    peaks, _ = find_peaks(smooth, distance=dist, prominence=0.02)
    return prof, smooth, ac, sp, peaks

def read_gsd_meter(img_path, fallback=0.03):
    try:
        import rasterio, warnings
        from rasterio.errors import NotGeoreferencedWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.open(img_path) as ds:
                T = ds.transform
                if ds.crs and (not ds.crs.is_geographic) and (not T.is_identity):
                    xr = abs(T.a) if T.a != 0 else fallback
                    yr = abs(T.e) if T.e != 0 else fallback
                    return float((xr + yr) / 2.0)
                return float(fallback)
    except Exception:
        return float(fallback)

def otsu_1d_safe(arr01):
    z = np.asarray(arr01, dtype=np.float32)
    z = z[np.isfinite(z)]
    if z.size < 2: return 0.5
    z = np.clip(z, 0, 1)
    if float(z.min()) >= float(z.max()): return float(z.mean())
    h,e = np.histogram(z, bins=128, range=(0,1))
    s = h.sum()
    if s == 0: return 0.5
    p = h.astype(np.float64) / float(s)
    w = np.cumsum(p)
    bins = (e[:-1] + e[1:]) / 2.0
    mu = np.cumsum(p * bins)
    mu_t = mu[-1]
    den = w*(1-w)
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma_b2 = (mu_t*w - mu)**2 / den
    if not np.isfinite(sigma_b2).any():
        return float(np.clip(np.median(z), 0, 1))
    k = int(np.nanargmax(sigma_b2))
    return float(bins[k])

def find_gaps_from_density(dens_smooth, thr, min_gap_px=5):
    below = dens_smooth < thr
    lab, n = ndi.label(below)
    gaps = []
    for k in range(1, n+1):
        idx = np.where(lab==k)[0]
        if idx.size >= min_gap_px:
            gaps.append((int(idx[0]), int(idx[-1]), int(idx[-1]-idx[0]+1)))
    return gaps

def clamp_interval_centered(center, height, lo, hi_exclusive):
    H2 = hi_exclusive - lo
    h = min(height, H2)
    y0 = int(round(center - h/2))
    y0 = max(lo, min(y0, hi_exclusive - h))
    y1 = y0 + h
    return y0, y1

def transform_ok(aff: Affine):
    if aff is None: return False
    vals = [aff.a, aff.b, aff.d, aff.e]
    if not np.all(np.isfinite(vals)): return False
    return (abs(aff.a) + abs(aff.e)) > 1e-12

def is_metric_crs(crs):
    if crs is None: return False
    s = str(crs).lower()
    return ("epsg:3857" in s) or ("epsg:326" in s) or ("epsg:327" in s) or ("metre" in s) or ("meter" in s)

def enforce_positive_gsd(aff: Affine, fallback=0.05):
    if aff is None:
        g = fallback; return Affine(g,0,0,0,-g,0), g, g
    gxd = float(np.hypot(aff.a, aff.b))
    gyd = float(np.hypot(aff.d, aff.e))
    if not np.isfinite(gxd) or gxd<=0 or not np.isfinite(gyd) or gyd<=0:
        g = fallback
        return Affine(g,0,aff.c,0,-g,aff.f), g, g
    return aff, gxd, gyd

def safe_gsd(g_est):
    if not np.isfinite(g_est) or g_est <= 0: return 0.05
    return float(np.clip(g_est, 0.005, 0.5))

def auto_georef(img_path, default_epsg="EPSG:32748"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        try:
            import rasterio
            with rasterio.open(img_path) as ds:
                crs = ds.crs
                aff = ds.transform
        except Exception:
            crs, aff = None, None
    if crs is not None and transform_ok(aff) and is_metric_crs(crs):
        aff, gx, gy = enforce_positive_gsd(aff)
        return crs, aff, gx, gy, "native"
    gsd_est = safe_gsd(read_gsd_meter(img_path, fallback=0.03))
    aff = Affine(gsd_est, 0, 0, 0, -gsd_est, 0)
    return default_epsg, aff, gsd_est, gsd_est, "fallback"

# ---------------------------
# Sidebar
# ---------------------------
with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Unggah citra (.tif/.tiff)", type=["tif", "tiff"])
    if up and up.size > 1024*1024*1024:
        st.error("File di atas 1 GB tidak diizinkan.")
        st.stop()

    st.markdown("---")
    st.header("Cropping Polygon (opsional)")
    use_crop = st.checkbox("Aktifkan polygon clip (QGIS-like)", value=True)
    all_touched = st.checkbox("all_touched (tebalkan rasterisasi)", value=False)
    max_canvas_width = st.slider("Lebar kanvas (px)", 500, 2500, 1200, step=50)
    stroke_width = st.slider("Tebal garis", 1, 12, 3)
    fill_alpha = st.slider("Opasitas isi poligon", 0.0, 1.0, 0.35, step=0.05)

    st.markdown("---")
    st.header("Parameter Grid")
    grid_size = st.number_input("Grid tile size (px)", min_value=100, max_value=2000, value=400, step=50)
    
    st.header("Parameter Segmentasi Kanopi")
    seg_method = st.selectbox(
        "Metode segmentasi",
        options=["exg_kmeans", "exgr_kmeans", "kmeans", "exg",  "exgr", "otsu"],
        index=0
    )
    EXG_THR = st.number_input("Nilai threshold (0..1) ExG/ExGR", min_value=0.0, max_value=1.0, value=0.2, step=0.1, format="%.2f")
    
    st.header("Parameter Kerapatan Baris")    
    min_gap_len_m = st.number_input("Min gap length (m)", min_value=0.0, max_value=50.0, value=0.5, step=0.1, format="%.2f")
    max_veg_frac = st.number_input("MAX_VEG_FRAC", min_value=0.01, max_value=1.00, value=0.10, step=0.01, format="%.2f")
    spacing_multiplier = st.number_input("Spacing multiplier (default spacing when unknown)", min_value=0.1, max_value=5.0, value=1.3, step=0.1, format="%.2f")
    
    st.header("Parameter CRS")      
    epsg_opt = st.text_input("EPSG code (opsional, contoh 32748)", value="")

    st.markdown("---")
    st.subheader("Filter kategori panjang gap")
    use_short = st.checkbox("Pendek (< 1 m)", value=True)
    use_medium = st.checkbox("Sedang (1–5 m)", value=True)
    use_long = st.checkbox("Panjang (> 5 m)", value=True)

    st.markdown("---")
    run_btn = st.button("Jalankan Pipeline")

COLOR_SHORT = "blue"
COLOR_MED   = "red"
COLOR_LONG  = "black"

def gap_category(length_m: float) -> str:
    if length_m < 1.0: return "short"
    elif length_m <= 5.0: return "medium"
    else: return "long"

def category_enabled(cat: str) -> bool:
    return (cat == "short" and use_short) or (cat == "medium" and use_medium) or (cat == "long" and use_long)

# ============================================================
# Tahap 0 — Kanvas polygon di ATAS gambar asli
# ============================================================
IMG_PATH_EARLY = None
rgb_preview = None

if up:
    IMG_PATH_EARLY = save_uploaded_temp(up)

    # -> Latar kanvas langsung dari GeoTIFF via rasterio + stretch RGB8
    try:
        bg_canvas_img, (Wp, Hp), (W_full, H_full) = tiff_to_rgb8_preview(IMG_PATH_EARLY, max_width=max_canvas_width)
    except Exception:
        # Fallback ke PIL jika rasterio gagal
        im = Image.open(IMG_PATH_EARLY).convert("RGB")
        if im.width > max_canvas_width:
            s = max_canvas_width / float(im.width)
            im = im.resize((max_canvas_width, max(1, int(round(im.height * s)))), Image.Resampling.LANCZOS)
        bg_canvas_img = im
        Wp, Hp = bg_canvas_img.size
        with rasterio.open(IMG_PATH_EARLY) as ds:
            W_full, H_full = ds.width, ds.height

    st.subheader("Tahap 0 — Gambar poligon pada kanvas (latar = gambar asli)")
    if use_crop:
        if not CANVAS_AVAILABLE:
            st.warning("Install: pip install streamlit-drawable-canvas")
        else:
            fill_rgba = f"rgba(0,255,0,{max(0.01, float(fill_alpha))})"
            canvas_res = st_canvas(
                fill_color=fill_rgba,
                stroke_width=int(stroke_width),
                stroke_color="#00ff00",
                background_image=bg_canvas_img,  # LATAR = GAMBAR ASLI
                background_color=None,           # penting agar latar tidak tertutup warna solid
                update_streamlit=True,
                width=Wp,
                height=Hp,
                drawing_mode="polygon",
                display_toolbar=True,
                key="crop_canvas"
            )
            if canvas_res and canvas_res.json_data is not None:
                st.session_state["crop_json"] = canvas_res.json_data
                st.session_state["canvas_wh"] = (Wp, Hp)

            # Preview mask ringan
            if "crop_json" in st.session_state:
                def _polys_from_json(json_data) -> List[List[Tuple[float,float]]]:
                    polys = []
                    if not json_data:
                        return polys
                    for obj in json_data.get("objects", []):
                        typ = str(obj.get("type", "")).lower()
                        pts = []
                        if typ == "polygon":
                            points = obj.get("points", [])
                            left   = float(obj.get("left", 0))
                            top    = float(obj.get("top", 0))
                            scaleX = float(obj.get("scaleX", 1))
                            scaleY = float(obj.get("scaleY", 1))
                            po = obj.get("pathOffset", {"x":0, "y":0})
                            offx = float(po.get("x", 0)); offy = float(po.get("y", 0))
                            for p in points:
                                x = left + (float(p.get("x",0)) - offx) * scaleX
                                y = top  + (float(p.get("y",0)) - offy) * scaleY
                                pts.append((x, y))
                        elif "path" in obj:
                            path = obj.get("path", [])
                            for seg in path:
                                if isinstance(seg, list) and len(seg) >= 3 and seg[0] in ("M","L","m","l"):
                                    pts.append((float(seg[1]), float(seg[2])))
                        if len(pts) >= 3:
                            polys.append(pts)
                    return polys

                polys_canvas = _polys_from_json(st.session_state.get("crop_json", {}))
                if polys_canvas:
                    rgb_prev_np = np.array(bg_canvas_img)
                    mask_prev = Image.new("L", (Wp, Hp), 0)
                    dr = ImageDraw.Draw(mask_prev)
                    for poly in polys_canvas:
                        dr.polygon(poly, outline=1, fill=1)
                    mask_prev_np = np.array(mask_prev, dtype=np.uint8)
                    overlay_prev = rgb_prev_np.copy()
                    overlay_prev[mask_prev_np == 0] = (overlay_prev[mask_prev_np == 0] * 0.3).astype(np.uint8)
                    figc, axc = plt.subplots(1,2, figsize=(10,4))
                    axc[0].imshow(mask_prev_np, cmap="gray"); axc[0].set_title("Mask (preview)"); axc[0].axis("off")
                    axc[1].imshow(overlay_prev); axc[1].set_title("Overlay preview"); axc[1].axis("off")
                    st.pyplot(figc)
                else:
                    st.info("Belum ada polygon. Pipeline akan memakai seluruh citra.")

# ============================================================
# Pipeline
# ============================================================
if run_btn:
    if not up:
        st.error("Unggah file TIF terlebih dahulu."); st.stop()

    # Direktori kerja
    WORK = os.path.join(tempfile.mkdtemp(prefix="cane_run_"), f"tiles_{grid_size}")
    DIR_TILES = os.path.join(WORK, "tiles")
    DIR_IDX   = os.path.join(WORK, "indices")
    DIR_SEG   = os.path.join(WORK, "seg")
    DIR_ORI   = os.path.join(WORK, "oriented")
    DIR_ROWS  = os.path.join(WORK, "rows")
    DIR_GAPS  = os.path.join(WORK, "gaps")
    DIR_BACK  = os.path.join(WORK, "backrot")
    DIR_DSLV  = os.path.join(WORK, "dissolve")
    DIR_UTM   = os.path.join(WORK, "utm")
    DIR_S11   = os.path.join(WORK, "stage11")
    for d in [DIR_TILES, DIR_IDX, DIR_SEG, DIR_ORI, DIR_ROWS, DIR_GAPS, DIR_BACK, DIR_DSLV, DIR_UTM, DIR_S11]:
        os.makedirs(d, exist_ok=True)

    GLOBAL_START = time.time()
    SRC_PATH = save_uploaded_temp(up)

    # ---------- Clip by mask (QGIS-like) jika aktif ----------
    CLIPPED_PATH = SRC_PATH
    valid_mask_full = None  # akan diisi jika clip jalan
    if use_crop and CANVAS_AVAILABLE and ("crop_json" in st.session_state) and ("canvas_wh" in st.session_state):
        # 1) Ambil poligon dari kanvas (koordinat kanvas → piksel asli → koordinat geospasial)
        def _polys_from_json(json_data) -> List[List[Tuple[float,float]]]:
            polys = []
            if not json_data:
                return polys
            for obj in json_data.get("objects", []):
                typ = str(obj.get("type", "")).lower()
                pts = []
                if typ == "polygon":
                    points = obj.get("points", [])
                    left   = float(obj.get("left", 0))
                    top    = float(obj.get("top", 0))
                    scaleX = float(obj.get("scaleX", 1))
                    scaleY = float(obj.get("scaleY", 1))
                    po = obj.get("pathOffset", {"x":0, "y":0})
                    offx = float(po.get("x", 0)); offy = float(po.get("y", 0))
                    for p in points:
                        x = left + (float(p.get("x",0)) - offx) * scaleX
                        y = top  + (float(p.get("y",0)) - offy) * scaleY
                        pts.append((x, y))
                elif "path" in obj:
                    path = obj.get("path", [])
                    for seg in path:
                        if isinstance(seg, list) and len(seg) >= 3 and seg[0] in ("M","L","m","l"):
                            pts.append((float(seg[1]), float(seg[2])))
                if len(pts) >= 3:
                    polys.append(pts)
            return polys

        polys_canvas = _polys_from_json(st.session_state["crop_json"])
        if polys_canvas:
            Wc, Hc = st.session_state["canvas_wh"]
            with rasterio.open(SRC_PATH) as ds:
                T_in = ds.transform
                H0, W0 = ds.height, ds.width
                sx = W0 / float(Wc)
                sy = H0 / float(Hc)

                # Kanvas → piksel → koordinat geospasial
                geoms = []
                for poly in polys_canvas:
                    pix_pts = [(x*sx, y*sy) for (x,y) in poly]
                    world_pts = [T_in * (px, py) for (px, py) in pix_pts]
                    geoms.append(shp_mapping(Polygon(world_pts)))

                out_img, out_transform = rio_mask(
                    ds, geoms,
                    crop=True, all_touched=bool(all_touched),
                    filled=True, nodata=0
                )
                profile = ds.profile
                profile.update({
                    "height": out_img.shape[1],
                    "width":  out_img.shape[2],
                    "transform": out_transform,
                    "nodata": 0
                })
                CLIPPED_PATH = os.path.join(WORK, "clipped.tif")
                with rasterio.open(CLIPPED_PATH, "w", **profile) as dst:
                    dst.write(out_img)

                valid_mask_full = np.any(out_img != 0, axis=0).astype(np.uint8)
        else:
            st.info("Polygon tidak ditemukan. Melewatkan clip.")

    IMG_PATH = CLIPPED_PATH

    # ---------- Tahap 1 — Tampilkan Gambar setelah clip ----------
    st.subheader("Tahap 1 — Gambar setelah clip polygon")
    rgb = load_rgb(IMG_PATH)
    if valid_mask_full is None:
        valid_mask_full = np.ones(rgb.shape[:2], dtype=np.uint8)

    H, W = rgb.shape[:2]
    rgb_prev = downscale_for_plot(rgb, max_side=1500)
    R, Gc, Bc = rgb_prev[...,0], rgb_prev[...,1], rgb_prev[...,2]
    fig1, axes = plt.subplots(1, 4, figsize=(12, 5))
    axes[0].imshow(rgb_prev); axes[0].set_title("RGB (clipped)"); axes[0].axis("off")
    axes[1].imshow(R, cmap="Reds"); axes[1].set_title("R"); axes[1].axis("off")
    axes[2].imshow(Gc, cmap="Greens"); axes[2].set_title("G"); axes[2].axis("off")
    axes[3].imshow(Bc, cmap="Blues"); axes[3].set_title("B"); axes[3].axis("off")
    plt.tight_layout(); st.pyplot(fig1)

    # ---------- Tahap 2 — Grid ----------
    st.subheader(f"Tahap 2 — Preprocessing: Grid {grid_size}×{grid_size}")
    df_tiles, y_starts, x_starts = ensure_grid_no_merge(rgb, block=grid_size, out_dir=DIR_TILES)
    fig2, axp = plt.subplots(figsize=(6.5, 6.5))
    axp.imshow(rgb_prev)
    axp.set_title(f"Grid preview (block={grid_size})")
    axp.axis("off")
    hp, wp = rgb_prev.shape[0], rgb_prev.shape[1]
    sx = wp / float(W)
    sy = hp / float(H)
    xs = list(x_starts) + [W]
    ys = list(y_starts) + [H]
    for x in xs: axp.axvline(x * sx - 0.5, color="yellow", lw=0.8, alpha=0.9)
    for y in ys: axp.axhline(y * sy - 0.5, color="yellow", lw=0.8, alpha=0.9)
    plt.tight_layout()
    st.pyplot(fig2)
    st.dataframe(df_tiles.head())

    # ---------- Tahap 3 — ExG sampling ----------
    st.subheader("Tahap 3 — Indeks Vegetasi RGB: ExG (low-memory)")
    exg_lo, exg_hi, _ = estimate_exg_lo_hi(rgb, target_samples=2_000_000)
    exgr_lo, exgr_hi, _ = estimate_exgr_lo_hi(rgb, target_samples=2_000_000)
    st.write(f"ExG lo/hi (1–99 pct) ≈ **{exg_lo:.3f} / {exg_hi:.3f}**")

    rec0 = df_tiles.iloc[0]
    y0,y1,x0,x1 = map(int,(rec0.y0,rec0.y1,rec0.x0,rec0.x1))
    tile_rgb0 = rgb[y0:y1, x0:x1]
    tile_exg0 = exg_norm_tile(tile_rgb0, exg_lo, exg_hi)
    tile_exgr0 = exgr_norm_tile(tile_rgb0, exgr_lo, exgr_hi)
    Image.fromarray((np.clip(tile_exg0,0,1)*255).astype(np.uint8)).save(os.path.join(DIR_IDX, "ExG_norm_tile0.png"))
    Image.fromarray((np.clip(tile_exgr0,0,1)*255).astype(np.uint8)).save(os.path.join(DIR_IDX, "ExGR_norm_tile0.png"))
    fig3, ax = plt.subplots(1,3, figsize=(8,3))
    ax[0].imshow(tile_rgb0); ax[0].set_title(f"RGB Tile {int(rec0.tile_id)}"); ax[0].axis("off")
    ax[1].imshow(tile_exg0, cmap="gray", vmin=0, vmax=1); ax[1].set_title("ExG_norm (tile0)"); ax[1].axis("off")
    ax[2].imshow(tile_exgr0, cmap="gray", vmin=0, vmax=1); ax[2].set_title("ExGR_norm"); ax[2].axis("off")
    plt.tight_layout(); st.pyplot(fig3)

    # ---------- Tahap 4 — Segmentasi ----------
    st.subheader("Tahap 4 — Segmentasi Kanopi")
    SEG_METHOD = seg_method
    KMEANS_MIN_COMPONENT = 100
    HYB_MIN_KEEP  = 100
    bin_full = np.zeros((H, W), dtype=np.uint8)

    def _area_keep(mask_bool, min_keep):
        if min_keep <= 0:
            return mask_bool.astype(np.uint8)
        lab, n = ndi.label(mask_bool)
        if n == 0:
            return mask_bool.astype(np.uint8)
        sizes = ndi.sum(np.ones_like(mask_bool), lab, index=np.arange(1, n+1))
        keep = np.zeros(n+1, dtype=bool); keep[1:][sizes >= min_keep] = True
        return (keep[lab]).astype(np.uint8)

    def make_row_panel(sub_rgb, vm, title, seg_method="kmeans"):
        seg = seg_method.lower()
        sub_exg  = exg_norm_tile(sub_rgb, exg_lo, exg_hi)
        sub_exgr = exgr_norm_tile(sub_rgb, exgr_lo, exgr_hi)

        if seg == "kmeans":
            b0, centers = exgr_kmeans_veg_mask(sub_rgb, k=2, sample_px=200_000,
                                               min_keep=KMEANS_MIN_COMPONENT, valid_mask=vm)
            subtitle = f"KMeans centers(ExGR,r,g,b): {np.round(centers,3)}"
        elif seg == "exg":
            t = float(EXG_THR)
            b0 = ((sub_exg >= t) & vm).astype(np.uint8)
            b0 = _area_keep(b0.astype(bool), HYB_MIN_KEEP); subtitle = f"ExG thr={t:.3f}"
        elif seg == "exgr":
            t = float(EXG_THR)
            b0 = ((sub_exgr >= t) & vm).astype(np.uint8)
            b0 = _area_keep(b0.astype(bool), HYB_MIN_KEEP); subtitle = f"ExGR thr={t:.3f}"
        elif seg == "exg_kmeans":
            km_mask, centers = exg_kmeans_veg_mask(sub_rgb, k=2, sample_px=200_000, min_keep=0, valid_mask=vm)
            t = float(EXG_THR); exg_mask = ((sub_exg >= t) & vm).astype(np.uint8)
            b0 = (km_mask.astype(bool) & exg_mask.astype(bool)).astype(np.uint8)
            b0 = _area_keep(b0.astype(bool), HYB_MIN_KEEP)
            subtitle = f"Hybrid ExG-KMeans[AND] thr={t:.3f} centers={np.round(centers,3)}"
        elif seg == "exgr_kmeans":
            km_mask, centers = exgr_kmeans_veg_mask(sub_rgb, k=2, sample_px=200_000, min_keep=0, valid_mask=vm)
            t = float(EXG_THR); exgr_mask = ((sub_exgr >= t) & vm).astype(np.uint8)
            b0 = (km_mask.astype(bool) & exgr_mask.astype(bool)).astype(np.uint8)
            b0 = _area_keep(b0.astype(bool), HYB_MIN_KEEP)
            subtitle = f"Hybrid ExGR-KMeans[AND] thr={t:.3f} centers={np.round(centers,3)}"
        else:
            t = otsu01(sub_exg, mask=vm)
            b0 = ((sub_exg >= t) & vm).astype(np.uint8); subtitle = f"Otsu thr={t:.3f}"

        Ht, Wt = sub_exg.shape
        TILE_SHOW = 256; COLS=4; PAD=8
        scale  = TILE_SHOW / float(Wt)
        nh, nw = int(round(Ht * scale)), TILE_SHOW

        img_comb = Image.fromarray((np.clip(sub_exg,0,1)*255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR).convert("RGB")
        img_bin  = Image.fromarray((b0*255).astype(np.uint8)).resize((nw, nh), Image.Resampling.NEAREST).convert("RGB")
        imgs = [img_comb, img_bin, img_bin.copy(), img_bin.copy()]
        labels = ["COMB(ExG)", subtitle, "Binary view 2", "Final"]

        row_w = COLS * nw + (COLS + 1) * PAD
        row_h = nh + 2 * PAD + 18
        canvas = Image.new("RGB", (row_w, row_h), (245, 245, 245))
        xs = [PAD + k * (nw + PAD) for k in range(COLS)]
        dr = ImageDraw.Draw(canvas)
        for k, im in enumerate(imgs):
            canvas.paste(im, (xs[k], PAD)); dr.text((xs[k], 2), labels[k], fill=(0, 0, 0))
        dr.text((PAD, nh + PAD + 2), title, fill=(0, 0, 0))
        return canvas, b0

    for rec in df_tiles.itertuples(index=False):
        y0,y1,x0,x1 = map(int,(rec.y0,rec.y1,rec.x0,rec.x1))
        sub_r = rgb[y0:y1, x0:x1]
        vm    = valid_mask_full[y0:y1, x0:x1].astype(bool)
        row_img, b_mask = make_row_panel(sub_r, vm, f"r{int(rec.row)} c{int(rec.col)} | id {int(rec.tile_id)}", seg_method=SEG_METHOD)
        bin_full[y0:y1, x0:x1] = b_mask.astype(np.uint8)

        if int(rec.tile_id) == 0:
            tile_path = os.path.join(DIR_SEG, f"tile_{int(rec.tile_id):03d}_panel.png")
            row_img.save(tile_path)
            imgp = np.array(row_img)
            fig4 = plt.figure(figsize=(10, 10 * imgp.shape[0] / imgp.shape[1]))
            plt.imshow(imgp); plt.axis("off"); plt.title(f"Tile {int(rec.tile_id)} (visual)")
            st.pyplot(fig4)

    Image.fromarray((bin_full * 255)).save(os.path.join(DIR_SEG, "canopy_binary_full.png"))
    st.success(f"Segmentasi selesai ({SEG_METHOD}).")

    # ---------- Tahap 5 — Orientasi ----------
    st.subheader("Tahap 5 — Estimasi Orientasi Baris + Rotasi Horizontal")
    H_pad = int(np.ceil(H / grid_size) * grid_size); W_pad = int(np.ceil(W / grid_size) * grid_size)
    padded = np.pad(rgb, ((0, H_pad - H), (0, W_pad - W), (0, 0)), mode="edge")
    veg_full = np.pad(bin_full, ((0, H_pad - H), (0, W_pad - W)), mode="edge")

    records = []
    rows = df_tiles["row"].max() + 1; cols = df_tiles["col"].max() + 1
    for r_ in df_tiles.itertuples(index=False):
        y0,y1,x0,x1 = map(int,(r_.y0, r_.y1, r_.x0, r_.x1))
        tile = padded[y0:y1, x0:x1]
        vm   = veg_full[y0:y1, x0:x1].astype(bool)
        th, r_ratio, r_norm, g_ratio, g_norm, edge = estimate_theta_hybrid(tile, vm, crop=30)
        records.append({"tile_id": int(r_.tile_id), "row": int(r_.row), "col": int(r_.col),
                        "theta_peak_deg_raw": th, "r_ratio": r_ratio, "r_norm": r_norm,
                        "g_ratio": g_ratio, "g_norm": g_norm})
    df_theta = pd.DataFrame(records)
    theta_grid = np.full((rows, cols), np.nan, dtype=np.float32)
    conf_grid  = np.full((rows, cols), np.nan, dtype=np.float32)
    for _, rec in df_theta.iterrows():
        rr, cc = int(rec["row"]), int(rec["col"])
        theta_grid[rr, cc] = rec["theta_peak_deg_raw"]
        conf_grid[rr, cc]  = max(0.0, min(1.0, (rec["r_ratio"] - 1.0))) + max(0.0, min(1.0, (rec["g_ratio"] - 1.0)))
    theta_s = angle_field_smooth(theta_grid)

    rot_records = []
    for rr_ in df_tiles.itertuples(index=False):
        rr, cc = int(rr_.row), int(rr_.col)
        th_raw = float(df_theta[(df_theta.row==rr) & (df_theta.col==cc)]["theta_peak_deg_raw"].values[0])
        th_sm  = float(theta_s[rr, cc]) if not np.isnan(theta_s[rr, cc]) else th_raw
        conf   = float(conf_grid[rr, cc]) if not np.isnan(conf_grid[rr, cc]) else 0.5
        use_th = th_sm if (dewrap(th_raw, th_sm) > 12.0 and conf < 0.6) else th_raw
        rot_deg = 90.0 - use_th
        y0,y1,x0,x1 = map(int,(rr_.y0, rr_.y1, rr_.x0, rr_.x1))
        rot_img = ndi.rotate(padded[y0:y1, x0:x1], rot_deg, reshape=True, mode="nearest", order=1)
        out_rgb = os.path.join(DIR_ORI, f"rot_rgb_r{rr:02d}_c{cc:02d}.png")
        Image.fromarray(rot_img).save(out_rgb)
        rot_records.append({"tile_id": int(rr_.tile_id), "row": rr, "col": cc,
                            "theta_deg": float(use_th), "rot_deg_to_horizontal": float(rot_deg),
                            "conf": conf, "rot_rgb_path": out_rgb})
    df_ori = pd.DataFrame(rot_records)
    CSV_ORI = os.path.join(DIR_ORI, "tile_orientations.csv"); df_ori.to_csv(CSV_ORI, index=False)
    st.success(f"Orientasi tiles disimpan: {CSV_ORI}")

    rec0 = df_tiles[df_tiles["tile_id"] == 0].iloc[0] if (df_tiles["tile_id"] == 0).any() else df_tiles.iloc[0]
    y0, y1, x0, x1 = map(int, (rec0.y0, rec0.y1, rec0.x0, rec0.x1))
    tile = padded[y0:y1, x0:x1]
    vm = veg_full[y0:y1, x0:x1].astype(bool)
    m = df_ori[(df_ori.row == int(rec0.row)) & (df_ori.col == int(rec0.col))]
    rot_deg0 = float(m["rot_deg_to_horizontal"].values[0]) if len(m) else 0.0
    rot_img = ndi.rotate(tile, rot_deg0, reshape=True, mode="nearest", order=1)
    TILE_SHOW = 256; PAD = 8; COLS = 4
    def make_row_panel2(tile_rgb, veg_mask, rot_rgb, angle_deg, title):
        Ht, Wt = tile_rgb.shape[:2]
        scale = TILE_SHOW / float(Wt)
        nh, nw = int(round(Ht * scale)), TILE_SHOW
        rgb1 = Image.fromarray(tile_rgb).resize((nw, nh), Image.Resampling.BILINEAR)
        vm_u8 = (veg_mask.astype(np.uint8) * 255)
        vm_rgb = Image.fromarray(np.stack([vm_u8, vm_u8, vm_u8], -1)).resize((nw, nh), Image.Resampling.NEAREST)
        gray = (0.2989 * tile_rgb[..., 0] + 0.5870 * tile_rgb[..., 1] + 0.1140 * tile_rgb[..., 2]) / 255.0
        edge, _sx, _sy = sobel_edges(gray)
        edge_rgb = Image.fromarray(np.stack([to_u8_gray01(edge)] * 3, -1)).resize((nw, nh), Image.Resampling.BILINEAR)
        rot2 = Image.fromarray(rot_rgb).convert("RGB")
        wr, hr = rot2.size; s = min(nw / wr, nh / hr)
        rot2 = rot2.resize((max(1, int(wr * s)), max(1, int(hr * s))), Image.Resampling.BILINEAR)
        canvas_rot = Image.new("RGB", (nw, nh), (240, 240, 240))
        canvas_rot.paste(rot2, ((nw - rot2.size[0]) // 2, (nh - rot2.size[1]) // 2))
        dr = ImageDraw.Draw(canvas_rot); dr.text((4, 4), f"{angle_deg:.1f}°", fill=(0, 0, 0))
        row_w = COLS * nw + (COLS + 1) * PAD; row_h = nh + 2 * PAD + 18
        canvas = Image.new("RGB", (row_w, row_h), (245, 245, 245))
        xs = [PAD + k * (nw + PAD) for k in range(COLS)]
        labels = ["RGB", "VegMask", "Sobel", "Rotated"]
        for k, im in enumerate([rgb1, vm_rgb, edge_rgb, canvas_rot]):
            canvas.paste(im, (xs[k], PAD))
            ImageDraw.Draw(canvas).text((xs[k], 2), labels[k], fill=(0, 0, 0))
        ImageDraw.Draw(canvas).text((PAD, nh + PAD + 2), title, fill=(0, 0, 0))
        return canvas
    title0 = f"r{int(rec0.row)} c{int(rec0.col)} | id {int(rec0.tile_id)} | rot {rot_deg0:.1f}°"
    panel_img = make_row_panel2(tile, vm, rot_img, rot_deg0, title0)
    fig5 = plt.figure(figsize=(10, 10 * panel_img.size[1] / panel_img.size[0]))
    plt.imshow(panel_img); plt.axis("off"); plt.title("Tile 0 orientation panel")
    st.pyplot(fig5)

    # ---------- Tahap 6 — Deteksi pusat baris ----------
    st.subheader("Tahap 6 — Deteksi Pusat Baris")
    BIN_FULL = os.path.join(DIR_SEG, "canopy_binary_full.png")

    rgb_full = load_rgb(IMG_PATH)
    Hf, Wf = rgb_full.shape[:2]
    df_tiles_m, n_rows, n_cols = ensure_grid_merge(rgb_full, grid_size)

    df_ori2 = pd.read_csv(CSV_ORI) if os.path.exists(CSV_ORI) else pd.DataFrame([{"row": r, "col": c, "rot_deg_to_horizontal": 0.0}
                               for r in range(n_rows) for c in range(n_cols)])

    bin_full_u8 = (np.array(Image.open(BIN_FULL)) > 127).astype(np.uint8)

    records = []
    os.makedirs(DIR_ROWS, exist_ok=True)

    for rec in df_tiles_m.itertuples(index=False):
        r, c = int(rec.row), int(rec.col)
        y0, y1, x0, x1 = map(int, (rec.y0, rec.y1, rec.x0, rec.x1))
        tile_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        H_src = min(y1, bin_full_u8.shape[0]) - y0
        W_src = min(x1, bin_full_u8.shape[1]) - x0
        if H_src > 0 and W_src > 0:
            tile_mask[:H_src, :W_src] = bin_full_u8[y0:y0+H_src, x0:x0+W_src]
        m = df_ori2[(df_ori2.row == r) & (df_ori2.col == c)]
        rot_deg = float(m["rot_deg_to_horizontal"].values[0]) if len(m) else 0.0
        mask_rot = rotate_mask(tile_mask, rot_deg, reshape=True, order=0)
        prof, smooth, ac, sp, peaks = detect_centers(mask_rot, 8)
        out_mask_path = os.path.join(DIR_ROWS, f"rot_mask_r{r:02d}_c{c:02d}.png")
        Image.fromarray((mask_rot * 255).astype(np.uint8)).save(out_mask_path)
        records.append({
            "tile_id": int(rec.tile_id), "row": r, "col": c, "rot_deg": rot_deg,
            "n_rows": int(len(peaks)),
            "spacing_px": float(sp) if np.isfinite(sp) else np.nan,
            "centers_y": ";".join([str(int(p)) for p in peaks]),
            "mask_path": out_mask_path
        })

    df_rows = pd.DataFrame(records)
    CSV_ROWS = os.path.join(DIR_ROWS, "row_centers_per_tile.csv")
    df_rows.to_csv(CSV_ROWS, index=False)
    st.success(f"Row centers disimpan: {CSV_ROWS}")

    tile0 = df_tiles_m.iloc[0]
    r, c = int(tile0.row), int(tile0.col)
    y0, y1, x0, x1 = map(int, (tile0.y0, tile0.y1, tile0.x0, tile0.x1))

    row_info = df_rows[df_rows.tile_id == 0].iloc[0]
    rot_deg = float(row_info["rot_deg"])
    mask_rot = (np.array(Image.open(row_info["mask_path"])) > 127).astype(np.uint8)

    prof, smooth, ac, sp, peaks = detect_centers(mask_rot, 8)
    rgb_tile = rgb_full[y0:y1, x0:x1]
    rgb_rot = rotate_rgb(rgb_tile, rot_deg, reshape=True, order=1)

    rgb_rot_prev = downscale_for_plot(rgb_rot, max_side=1500)
    fig6, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(rgb_rot_prev); axes[0].set_title(f"RGB rot {rot_deg:.1f}° | tile 0"); axes[0].axis("off")
    axes[1].imshow(mask_rot, cmap="gray"); axes[1].set_title("Mask Rot + centers"); axes[1].axis("off")
    for yy in peaks: axes[1].axhline(int(yy), color="c", lw=0.8)
    y_axis = np.arange(len(prof))
    axes[2].plot(y_axis, prof, label="mean"); axes[2].plot(y_axis, smooth, label="smooth")
    if len(peaks): axes[2].plot(peaks, smooth[peaks], "ro", ms=3, label="peaks")
    axes[2].set_title(f"Profil Y | rows={len(peaks)} | sp≈{sp:.1f}px"); axes[2].legend()
    lag = np.arange(len(ac)); axes[3].plot(lag, ac, lw=1); axes[3].set_title("Autocorr")
    plt.tight_layout(); st.pyplot(fig6)

    # ---------- Tahap 7 — Sinyal kerapatan & gap ----------
    st.subheader("Tahap 7 — Sinyal Kerapatan & Deteksi Gap")
    GSD_FALLBACK_M         = 0.03
    DEFAULT_ROW_SPACING_M  = float(spacing_multiplier)
    POLY_THICKNESS_M       = 0.5
    MAX_VEG_FRAC           = float(max_veg_frac)

    gsd = read_gsd_meter(IMG_PATH, fallback=GSD_FALLBACK_M)
    DEFAULT_ROW_SPACING_PX = max(6, int(round(DEFAULT_ROW_SPACING_M / max(gsd, 1e-9))))
    POLY_THICKNESS_PX      = max(1, int(round(POLY_THICKNESS_M / max(gsd, 1e-9))))

    rgb_full = load_rgb(IMG_PATH)
    Hf, Wf = rgb_full.shape[:2]
    df_tiles_m, n_rows, n_cols = ensure_grid_merge(rgb_full, grid_size)

    df_ori2 = pd.read_csv(CSV_ORI) if os.path.exists(CSV_ORI) else pd.DataFrame([{"row":r, "col":c, "rot_deg_to_horizontal": 0.0}
                               for r in range(n_rows) for c in range(n_cols)])

    bin_full = (np.array(Image.open(os.path.join(DIR_SEG, "canopy_binary_full.png"))) > 127).astype(np.uint8)

    gap_records = []
    tile_viz_cache = {}

    for trow in df_tiles_m.itertuples(index=False):
        tile_id = int(trow.tile_id)
        r = int(trow.row); c = int(trow.col)
        y0, y1, x0, x1 = map(int, (trow.y0, trow.y1, trow.x0, trow.x1))
        tile_mask = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
        H_src = min(y1, bin_full.shape[0]) - y0
        W_src = min(x1, bin_full.shape[1]) - x0
        if H_src > 0 and W_src > 0:
            tile_mask[:H_src, :W_src] = bin_full[y0:y0+H_src, x0:x0+W_src]
        tile_rgb = rgb_full[y0:y1, x0:x1]
        q = df_ori2[(df_ori2.row==r) & (df_ori2.col==c)]
        rot_deg = float(q["rot_deg_to_horizontal"].values[0]) if len(q) else 0.0
        mask_rot  = rotate_mask(tile_mask, rot_deg, reshape=True, order=0).astype(bool)
        rgb_rot   = rotate_img(tile_rgb, rot_deg, reshape=True, order=1)
        valid_rot = rotate_mask(np.ones_like(tile_mask, dtype=np.uint8), rot_deg, reshape=True, order=0).astype(bool)
        _,_,_, spacing, peaks = detect_centers(mask_rot, 8)
        centers = list(map(int, peaks))
        if not np.isfinite(spacing) or spacing <= 0:
            spacing = float(DEFAULT_ROW_SPACING_PX)
        band_h = max(2, int(0.25*spacing))
        dens_list, thr_list, gaps_list, row_ids = [], [], [], []
        for ridx, yc in enumerate(centers):
            ylo = max(0, yc-band_h); yhi = min(mask_rot.shape[0], yc+band_h+1)
            strip  = mask_rot[ylo:yhi, :]
            vstrip = valid_rot[ylo:yhi, :]
            if strip.size == 0 or strip.shape[1] < 10:
                continue
            valid_count   = vstrip.sum(axis=0).astype(np.int32)
            min_valid_col = max(10, int(max(5, spacing/12)))
            valid_cols    = valid_count >= min_valid_col
            if valid_cols.sum() < min_valid_col:
                continue
            sum_strip = strip.sum(axis=0).astype(np.float32)
            denom     = np.maximum(valid_count, 1).astype(np.float32)
            dens      = sum_strip / denom
            dens[~valid_cols] = 1.0
            dens_s = ndi.gaussian_filter1d(dens, sigma=max(1.0, spacing/15.0))
            ds_valid = dens_s[valid_cols]
            if ds_valid.size < 2 or not np.isfinite(ds_valid).any():
                continue
            thr_otsu = otsu_1d_safe(ds_valid)
            thr      = float(min(thr_otsu, MAX_VEG_FRAC))
            min_gap_px_local = max(5, int(spacing/12))
            raw_gaps = find_gaps_from_density(dens_s, thr, min_gap_px=min_gap_px_local)
            gaps = [(int(xs), int(xe), int(L)) for (xs, xe, L) in raw_gaps if L >= min_gap_px_local]
            if not gaps: continue
            dens_list.append(dens_s)
            thr_list.append(thr)
            gaps_list.append(gaps)
            row_ids.append((ridx, yc))
            for (xs, xe, L2) in gaps:
                gap_records.append({
                    "tile_id": tile_id, "row": r, "col": c,
                    "row_idx": ridx, "y_center": int(yc),
                    "x_start": int(xs), "x_end": int(xe),
                    "length_px": int(L2), "length_m": float(L2*gsd),
                    "band_half": int(band_h), "thr": float(thr)
                })
        if tile_id == 0:
            tile_viz_cache[tile_id] = {
                "rgb_rot": rgb_rot, "mask_rot": mask_rot, "valid_rot": valid_rot,
                "dens_stack": np.vstack(dens_list) if len(dens_list) else None,
                "best": {"dens": dens_list[0] if len(dens_list) else None,
                         "thr":  thr_list[0]  if len(thr_list)  else None,
                         "gaps": gaps_list[0] if len(gaps_list) else [],
                         "row_meta": row_ids[0] if len(row_ids) else None},
                "centers": [yc for (_ridx, yc) in row_ids] if row_ids else [],
                "band_h": band_h, "rot_deg": rot_deg
            }

    df_gaps = pd.DataFrame(gap_records)
    CSV_GAPS = os.path.join(DIR_GAPS, "gap_segments_per_row_VALIDONLY.csv")
    df_gaps.to_csv(CSV_GAPS, index=False)

    if 0 in tile_viz_cache:
        cache = tile_viz_cache[0]
        fig7, axes = plt.subplots(1, 4, figsize=(16, 4))
        subg = df_gaps[df_gaps.tile_id == 0]
        ax0 = axes[0]
        ax0.imshow(downscale_for_plot(cache["rgb_rot"], max_side=1500)); ax0.axis("off")
        mask_h = cache["mask_rot"].shape[0]
        for yc in cache["centers"]:
            ax0.axhline(yc, color="y", lw=0.8)
        for _, g in subg.iterrows():
            Lm = float(g.length_m); cat = gap_category(Lm)
            if not category_enabled(cat): continue
            color = COLOR_SHORT if cat=="short" else (COLOR_MED if cat=="medium" else COLOR_LONG)
            y0p, y1p = clamp_interval_centered(int(g.y_center), POLY_THICKNESS_PX, 0, mask_h)
            ax0.add_patch(plt.Rectangle((g.x_start, y0p), g.x_end-g.x_start, y1p-y0p, color=color, alpha=0.35))
        ax0.set_title(f"Tile 0 RGB (rot={cache['rot_deg']:.1f}°)")

        ax1 = axes[1]
        ax1.imshow(cache["mask_rot"], cmap="gray")
        ax1.set_title("Mask rotated"); ax1.axis("off")

        ax2 = axes[2]
        if cache["dens_stack"] is not None:
            ax2.imshow(cache["dens_stack"], aspect="auto", cmap="gray")
        ax2.set_title("Density stack"); ax2.axis("off")

        ax3 = axes[3]
        if cache["best"]["dens"] is not None:
            dens = cache["best"]["dens"]; thr = cache["best"]["thr"]; gaps = cache["best"]["gaps"]
            ax3.plot(dens, lw=1.2); ax3.axhline(thr, color="r", ls="--")
            for (xs, xe, L) in gaps:
                Lm = L*gsd; cat = gap_category(Lm)
                if not category_enabled(cat): continue
                color = COLOR_SHORT if cat=="short" else (COLOR_MED if cat=="medium" else COLOR_LONG)
                ax3.axvspan(xs, xe, color=color, alpha=0.25)
            ax3.set_title("Density + gaps (berwarna)")
        plt.tight_layout()
        st.pyplot(fig7)

    st.info(f"Semua tile diproses. CSV gaps: {CSV_GAPS}")

    # ---------- Tahap 8 — Rotasi balik & mosaik ----------
    st.subheader("Tahap 8 — Rotasi Balik Rows & Gaps + Mosaik")
    def center_crop_or_pad(img, target_shape, fill=0):
        h, w = img.shape[:2]; th, tw = target_shape
        pad_top = max(0, (th - h)//2); pad_bottom = max(0, th - h - pad_top)
        pad_left = max(0, (tw - w)//2); pad_right = max(0, tw - w - pad_left)
        if pad_top or pad_bottom or pad_left or pad_right:
            if img.ndim == 2:
                img = np.pad(img, ((pad_top,pad_bottom),(pad_left,pad_right)), mode="constant", constant_values=fill)
            else:
                img = np.pad(img, ((pad_top,pad_bottom),(pad_left,pad_right),(0,0)), mode="constant", constant_values=fill)
            h,w = img.shape[:2]
        y0 = max(0, (h - th)//2); y1 = y0 + th
        x0 = max(0, (w - tw)//2); x1 = x0 + tw
        return img[y0:y1, x0:x1]

    def rotate_back_to_tile(mask_rot, rot_deg):
        return rotate_mask(mask_rot, -rot_deg, reshape=True, order=0)

    def paint_overlay(tile_rgb, rows_back, gaps_back, a_rows=0.5, a_gaps=0.6):
        out = tile_rgb.copy().astype(np.float32)
        if rows_back.any():
            mask = rows_back.astype(bool); overlay = np.zeros_like(out); overlay[...,1]=255.0
            out[mask] = (1-a_rows)*out[mask] + a_rows*overlay[mask]
        if gaps_back.any():
            mask = gaps_back.astype(bool); overlay = np.zeros_like(out); overlay[...,0]=255.0
            out[mask] = (1-a_gaps)*out[mask] + a_gaps*overlay[mask]
        return out.clip(0,255).astype(np.uint8)

    gsd = read_gsd_meter(IMG_PATH, fallback=0.03)
    POLY_THICKNESS_PX = max(1, int(round(0.5 / max(gsd, 1e-6))))

    rgb_full = load_rgb(IMG_PATH)
    df_tiles_m, n_rows, n_cols = ensure_grid_merge(rgb_full, grid_size)
    df_ori3  = pd.read_csv(CSV_ORI)  if os.path.exists(CSV_ORI)  else pd.DataFrame()
    df_rows3 = pd.read_csv(CSV_ROWS) if os.path.exists(CSV_ROWS) else pd.DataFrame()
    df_gaps3 = pd.read_csv(CSV_GAPS) if os.path.exists(CSV_GAPS) else pd.DataFrame()

    mosaic_out = rgb_full.copy()
    tile0_rgb = None; tile0_rows_back = None; tile0_gaps_back = None

    for trow in df_tiles_m.itertuples(index=False):
        tile_id = int(trow.tile_id); r, c = int(trow.row), int(trow.col)
        y0,y1,x0,x1 = map(int,(trow.y0,trow.y1,trow.x0,trow.x1))
        tile_rgb = rgb_full[y0:y1, x0:x1]
        rot_deg = 0.0
        if not df_ori3.empty:
            m = df_ori3[(df_ori3.row==r)&(df_ori3.col==c)]
            if len(m): rot_deg = float(m["rot_deg_to_horizontal"].values[0])
        rot_mask_path = os.path.join(DIR_ROWS, f"rot_mask_r{r:02d}_c{c:02d}.png")
        if os.path.exists(rot_mask_path):
            rot_mask = (np.array(Image.open(rot_mask_path))>127).astype(np.uint8)
        else:
            rot_mask = np.zeros((max(2, y1-y0), max(2, x1-x0)), dtype=np.uint8)
        Hrot, Wrot = rot_mask.shape
        centers = []
        rec_row = df_rows3[df_rows3.tile_id==tile_id]
        if not rec_row.empty and isinstance(rec_row.iloc[0].get("centers_y",""), str):
            centers = [int(v) for v in str(rec_row.iloc[0].centers_y).split(";") if len(v)]
        rows_rot = np.zeros_like(rot_mask, dtype=bool)
        for yc in centers:
            ylo, yhi = clamp_interval_centered(yc, max(1, int(round(0.2*POLY_THICKNESS_PX))), 0, Hrot)
            rows_rot[ylo:yhi, :] = True
        gaps_rot = np.zeros_like(rot_mask, dtype=bool)
        if not df_gaps3.empty:
            subg = df_gaps3[df_gaps3.tile_id==tile_id]
            for _, g in subg.iterrows():
                Lm = float(g.length_m)
                if not category_enabled(gap_category(Lm)):
                    continue
                yc, xs, xe = int(g.y_center), int(g.x_start), int(g.x_end)
                ylo, yhi = clamp_interval_centered(yc, POLY_THICKNESS_PX, 0, Hrot)
                xlo, xhi = max(0, xs), min(Wrot, xe+1)
                if yhi>ylo and xhi>xlo:
                    gaps_rot[ylo:yhi, xlo:xhi] = True
        rows_back_full = rotate_back_to_tile(rows_rot, rot_deg)
        gaps_back_full = rotate_back_to_tile(gaps_rot, rot_deg)
        th, tw = (y1-y0, x1-x0)
        rows_back = center_crop_or_pad(rows_back_full.astype(np.uint8), (th, tw), fill=0).astype(bool)
        gaps_back = center_crop_or_pad(gaps_back_full.astype(np.uint8), (th, tw), fill=0).astype(bool)
        Image.fromarray((rows_back.astype(np.uint8)*255)).save(os.path.join(DIR_BACK, f"rows_back_r{r:02d}_c{c:02d}.png"))
        Image.fromarray((gaps_back.astype(np.uint8)*255)).save(os.path.join(DIR_BACK, f"gaps_back_r{r:02d}_c{c:02d}.png"))
        mosaic_out[y0:y1, x0:x1] = paint_overlay(tile_rgb, rows_back, gaps_back)
        if tile_id == 0:
            tile0_rgb = tile_rgb; tile0_rows_back = rows_back; tile0_gaps_back = gaps_back

    mosaic_path = os.path.join(DIR_BACK, "mosaic_back_overlay.png")
    Image.fromarray(mosaic_out).save(mosaic_path)
    st.success(f"Mosaik disimpan: {mosaic_path}")
    st.write(f"GSD≈{gsd:.3f} m/px | POLY_THICKNESS={0.5} m ({POLY_THICKNESS_PX}px)")

    if tile0_rgb is not None:
        overlay = paint_overlay(tile0_rgb, tile0_rows_back, tile0_gaps_back)
        fig8, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(tile0_rgb); axes[0].set_title("Tile 0 RGB"); axes[0].axis("off")
        axes[1].imshow(tile0_rows_back, cmap="gray"); axes[1].set_title("Rows_back"); axes[1].axis("off")
        axes[2].imshow(tile0_gaps_back, cmap="gray"); axes[2].set_title("Gaps_back"); axes[2].axis("off")
        axes[3].imshow(overlay); axes[3].set_title("Overlay"); axes[3].axis("off")
        plt.tight_layout(); st.pyplot(fig8)

    # ---------- Tahap 9 — Dissolve ----------
    st.subheader("Tahap 9 — Dissolve Rows & Gaps")
    rows_union = np.zeros((H, W), dtype=np.uint8)
    gaps_union = np.zeros((H, W), dtype=np.uint8)

    for t in df_tiles_m.itertuples(index=False):
        r,c = int(t.row), int(t.col)
        y0,y1,x0,x1 = map(int,(t.y0,t.y1,t.x0,t.x1))
        rp = os.path.join(DIR_BACK, f"rows_back_r{r:02d}_c{c:02d}.png")
        gp = os.path.join(DIR_BACK, f"gaps_back_r{r:02d}_c{c:02d}.png")
        if os.path.exists(rp):
            rb = (np.array(Image.open(rp))>127).astype(np.uint8)
            rows_union[y0:y1, x0:x1] = np.maximum(rows_union[y0:y1, x0:x1], rb)
        if os.path.exists(gp):
            gb = (np.array(Image.open(gp))>127).astype(np.uint8)
            gaps_union[y0:y1, x0:x1] = np.maximum(gaps_union[y0:y1, x0:x1], gb)

    rows_union = ndi.binary_closing(rows_union, structure=np.ones((3,3))).astype(np.uint8)
    gaps_union = ndi.binary_closing(gaps_union, structure=np.ones((3,3))).astype(np.uint8)

    Image.fromarray((rows_union*255).astype(np.uint8)).save(os.path.join(DIR_DSLV, "rows_dissolved.png"))
    Image.fromarray((gaps_union*255).astype(np.uint8)).save(os.path.join(DIR_DSLV, "gaps_dissolved.png"))

    overlay_img = rgb.copy().astype(np.float32)
    if rows_union.any():
        mask = rows_union.astype(bool); green = np.zeros_like(overlay_img); green[...,1]=255.0
        overlay_img[mask] = 0.5*overlay_img[mask] + 0.5*green[mask]
    if gaps_union.any():
        mask = gaps_union.astype(bool); red = np.zeros_like(overlay_img); red[...,0]=255.0
        overlay_img[mask] = 0.6*overlay_img[mask] + 0.4*red[mask]
    overlay_img = overlay_img.clip(0,255).astype(np.uint8)
    OVERLAY_UNION_PATH = os.path.join(DIR_DSLV, "overlay_dissolved.png")
    Image.fromarray(overlay_img).save(OVERLAY_UNION_PATH)

    rows_prev = downscale_mask_for_plot(rows_union, max_side=1200)
    gaps_prev = downscale_mask_for_plot(gaps_union, max_side=1200)
    ov_prev   = downscale_for_plot(overlay_img, max_side=1200)

    fig9, ax = plt.subplots(1, 3, figsize=(16, 6))
    ax[0].imshow(rows_prev, cmap="gray", vmin=0, vmax=255); ax[0].set_title("Rows_dissolved"); ax[0].axis("off")
    ax[1].imshow(gaps_prev, cmap="gray", vmin=0, vmax=255); ax[1].set_title("Gaps_dissolved"); ax[1].axis("off")
    ax[2].imshow(ov_prev); ax[2].set_title("Overlay preview"); ax[2].axis("off")
    plt.tight_layout(); st.pyplot(fig9)

    # ---------- Tahap 10 — Ekspor ----------
    st.subheader("Tahap 10 — Visualisasi & Ekspor Akhir")
    DEFAULT_CRS = f"EPSG:{epsg_opt.strip()}" if epsg_opt.strip() else "EPSG:32748"
    src_crs, T_src, xres, yres, mode_geo = auto_georef(IMG_PATH, default_epsg=DEFAULT_CRS)
    st.write(f"Georeferensi: mode={mode_geo}, CRS={src_crs}, GSD≈{xres:.3f} m")

    gap_lbl, gap_n = ndi.label(gaps_union.astype(bool))
    sizes = ndi.sum(np.ones_like(gaps_union, dtype=np.int32), gap_lbl, index=np.arange(1, gap_n+1))

    components = []
    for i in range(1, gap_n+1):
        area_px = int(sizes[i-1])
        mask_i = (gap_lbl == i)
        if not np.any(mask_i):
            continue
        ys, xs = np.where(mask_i)
        h_px = ys.max() - ys.min() + 1
        w_px = xs.max() - xs.min() + 1
        length_m = float(max(w_px * xres, h_px * yres))
        area_m2  = float(area_px) * (xres * yres)
        components.append({"component_id": i, "area_px": area_px, "length_m": length_m, "area_m2": area_m2, "category": gap_category(length_m)})

    df_all = pd.DataFrame(components).sort_values("length_m", ascending=False)
    METRICS_CSV = os.path.join(DIR_S11, "gap_components_metrics.csv")
    df_all.to_csv(METRICS_CSV, index=False)

    df_cat_filt = df_all[df_all["length_m"] >= float(min_gap_len_m)].copy()
    df_cat_filt = df_cat_filt[df_cat_filt["category"].isin(
        [c for c, ok in zip(["short","medium","long"], [use_short,use_medium,use_long]) if ok]
    )]
    FILTERED_CSV = os.path.join(DIR_S11, "gaps_filtered_by_category.csv")
    df_cat_filt.to_csv(FILTERED_CSV, index=False)

    keep_ids = df_cat_filt["component_id"].astype(int).to_numpy()
    gaps_mask_filtered = np.isin(gap_lbl, keep_ids)

    features = []
    polygons = []
    for comp_id in keep_ids:
        mask_i = (gap_lbl == comp_id).astype(np.uint8)
        contours, _ = cv2.findContours(mask_i, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pts = cnt.squeeze(1)
            coords = [T_src * (float(x), float(y)) for x, y in pts]  # T_src dari hasil clip sudah offset
            poly = Polygon(coords)
            if not poly.is_valid or poly.area == 0:
                continue
            polygons.append(poly)
            c_row = df_cat_filt.loc[df_cat_filt.component_id==comp_id].iloc[0]
            features.append({
                "type": "Feature",
                "properties": {
                    "component_id": int(comp_id),
                    "length_m": float(c_row.length_m),
                    "area_m2": float(c_row.area_m2),
                    "category": str(c_row.category),
                },
                "geometry": json.loads(gpd.GeoSeries([poly]).to_json())["features"][0]["geometry"]
            })

    gj = {"type": "FeatureCollection","name": "gaps_filtered","crs": {"type":"name","properties":{"name": str(src_crs)}},"features": features}
    OUT_GJ = os.path.join(DIR_UTM, "gaps_filtered.geojson")
    with open(OUT_GJ, "w") as f: json.dump(gj, f)
    st.success(f"GeoJSON exported: {OUT_GJ}")

    OUT_SHP = os.path.join(DIR_UTM, "gaps_filtered.shp")
    try:
        gdf = gpd.GeoDataFrame([f["properties"] for f in features], geometry=polygons, crs=str(src_crs))
        gdf.to_file(OUT_SHP, driver="ESRI Shapefile", encoding="utf-8")
        st.success(f"Shapefile exported: {OUT_SHP}")
    except Exception as e:
        st.warning(f"Gagal ekspor shapefile: {e}")

    # Overlay kategori untuk optional unduhan
    mask_short = np.isin(gap_lbl, df_all.loc[df_all.category=="short","component_id"].astype(int).to_numpy())
    mask_med   = np.isin(gap_lbl, df_all.loc[df_all.category=="medium","component_id"].astype(int).to_numpy())
    mask_long  = np.isin(gap_lbl, df_all.loc[df_all.category=="long","component_id"].astype(int).to_numpy())

    overlay_c = rgb.copy().astype(np.float32)
    if use_short and mask_short.any():
        m = mask_short.astype(bool); y = np.zeros_like(overlay_c); y[...,2]=255.0
        overlay_c[m] = 0.6*overlay_c[m] + 0.4*y[m]
    if use_medium and mask_med.any():
        m = mask_med.astype(bool); o = np.zeros_like(overlay_c); o[...,0]=255.0
        overlay_c[m] = 0.6*overlay_c[m] + 0.4*o[m]
    if use_long and mask_long.any():
        m = mask_long.astype(bool); r = np.zeros_like(overlay_c); r[...,0]=160.0; r[...,1]=32.0; r[...,2]=240.0
        overlay_c[m] = 0.6*overlay_c[m] + 0.4*r[m]
    overlay_c = overlay_c.clip(0,255).astype(np.uint8)
    OVERLAY_CAT_PATH = os.path.join(DIR_DSLV, "overlay_category.png")
    Image.fromarray(overlay_c).save(OVERLAY_CAT_PATH)

    rgb_prev2   = downscale_for_plot(rgb, max_side=1200)
    rows_prev2  = downscale_mask_for_plot(rows_union, max_side=1200)
    gaps_prev2  = downscale_mask_for_plot(gaps_mask_filtered, max_side=1200)
    overlay_prev = downscale_for_plot(overlay_c, max_side=1200)

    fig10, ax = plt.subplots(1, 4, figsize=(16, 4.5))
    ax[0].imshow(rgb_prev2);     ax[0].set_title("RGB");                 ax[0].axis("off")
    ax[1].imshow(rows_prev2, cmap="gray", vmin=0, vmax=255); ax[1].set_title("Rows mask"); ax[1].axis("off")
    ax[2].imshow(gaps_prev2, cmap="gray", vmin=0, vmax=255); ax[2].set_title("Gaps (filtered)"); ax[2].axis("off")
    ax[3].imshow(overlay_prev); ax[3].set_title("Overlay kategori");  ax[3].axis("off")
    plt.tight_layout(); st.pyplot(fig10)

    total_components = int(len(df_cat_filt))
    total_length     = float(df_cat_filt["length_m"].sum()) if total_components else 0.0
    avg_length       = float(df_cat_filt["length_m"].mean()) if total_components else 0.0
    st.write(f"TOTAL COMPONENTS (sesuai filter): **{total_components}**")
    st.write(f"TOTAL LENGTH: **{total_length:.2f} m** | AVG: **{avg_length:.2f} m**")
    st.dataframe(df_cat_filt[["component_id","length_m","area_m2","category"]].reset_index(drop=True))

    # ---------- Tombol EKSPOR ----------
    st.markdown("---")
    st.subheader("Unduh hasil")

    def _file_bytes(p):
        with open(p, "rb") as f:
            return f.read()

    # PNG overlay (asli + rows + gaps)
    if os.path.exists(OVERLAY_UNION_PATH):
        st.download_button(
            "Unduh Overlay PNG (rows+gaps, union)",
            data=_file_bytes(OVERLAY_UNION_PATH),
            file_name="overlay_rows_gaps.png",
            mime="image/png"
        )
    # PNG mosaic overlay per-tile (opsional)
    if os.path.exists(mosaic_path):
        st.download_button(
            "Unduh Mosaic Overlay PNG",
            data=_file_bytes(mosaic_path),
            file_name="mosaic_back_overlay.png",
            mime="image/png"
        )
    # PNG overlay kategori (opsional)
    if os.path.exists(OVERLAY_CAT_PATH):
        st.download_button(
            "Unduh Overlay PNG (kategori warna)",
            data=_file_bytes(OVERLAY_CAT_PATH),
            file_name="overlay_kategori.png",
            mime="image/png"
        )

    # CSV data gap
    if os.path.exists(CSV_GAPS):
        st.download_button(
            "Unduh CSV Gap (per segmen baris)",
            data=_file_bytes(CSV_GAPS),
            file_name="gaps_raw.csv",
            mime="text/csv"
        )
    if os.path.exists(FILTERED_CSV):
        st.download_button(
            "Unduh CSV Gap (filtered)",
            data=_file_bytes(FILTERED_CSV),
            file_name="gaps_filtered.csv",
            mime="text/csv"
        )
    if os.path.exists(METRICS_CSV):
        st.download_button(
            "Unduh CSV Komponen (metrik)",
            data=_file_bytes(METRICS_CSV),
            file_name="gap_components_metrics.csv",
            mime="text/csv"
        )

    # GeoJSON
    if os.path.exists(OUT_GJ):
        st.download_button(
            "Unduh Polygon GeoJSON",
            data=_file_bytes(OUT_GJ),
            file_name="gaps_filtered.geojson",
            mime="application/geo+json"
        )

    # Shapefile → ZIP
    shp_zip_path = None
    shp_base = os.path.splitext(OUT_SHP)[0]
    shp_parts = []
    for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".sbn", ".sbx"]:
        p = shp_base + ext
        if os.path.exists(p):
            shp_parts.append(p)
    if len(shp_parts) >= 3 and os.path.exists(OUT_SHP):
        shp_zip_path = os.path.join(DIR_UTM, "gaps_filtered_shapefile.zip")
        try:
            with zipfile.ZipFile(shp_zip_path, "w", zipfile.ZIP_DEFLATED) as z:
                for p in shp_parts:
                    z.write(p, arcname=os.path.basename(p))
        except Exception as e:
            st.warning(f"Gagal membuat ZIP shapefile: {e}")

    if shp_zip_path and os.path.exists(shp_zip_path):
        st.download_button(
            "Unduh Shapefile (ZIP)",
            data=_file_bytes(shp_zip_path),
            file_name="gaps_filtered_shapefile.zip",
            mime="application/zip"
        )

    total_secs = time.time() - GLOBAL_START
    st.info(f"Total running time: {str(timedelta(seconds=int(total_secs)))} ({total_secs:.1f}s)")
