"""
preprocess_all_cities.py
────────────────────────
Generates 128×128 image patches (embedding + LCZ label) for multiple cities.
Uses 50% overlap sliding window.

NEW: Single EU-wide LCZ map is clipped + reprojected to each city's embedding
     tile extent before patching. The sliding window then runs on a perfectly
     aligned (H, W) LCZ array — same shape as the embedding.

Patch filenames:  Bern_r0_c0.tif,  Basel_r128_c256.tif  etc.
Output structure:
    patches_alphaEarth_overlapped/
        images/   ← embedding patches  (float32, N bands)
        lcz/      ← LCZ label patches  (uint8,   1 band)
"""

import os
import json
import numpy as np
import rasterio as rio
import rasterio.transform
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from rasterio.warp import transform_bounds
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import ListedColormap
from PIL import ImageColor
import matplotlib.patches as mpatches

# ──────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────
BASE_DIR = "D:/DeepLearning/deep-learning-lcz"

# Single EU-wide LCZ map — shared by all cities
EU_LCZ_RASTER = f"{BASE_DIR}/AlphaEarth/LCZ/eu_map.tif"

CITIES = {
    "Bern": {
        "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Bern_AlphaEarth_aligned_fixed.tif",
    },
    "Basel": {
        "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Basel_AlphaEarth_aligned_fixed.tif",
    },
    "Zurich": {
        "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Zurich_AlphaEarth_aligned_fixed.tif",
    },
    "Geneva": {
        "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Geneva_AlphaEarth_aligned_fixed.tif",
    },
    "Lucern": {
        "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Laucern_AlphaEarth_aligned_fixed.tif",
    },
}

IMAGE_WIDTH      = 128
STRIDE           = IMAGE_WIDTH #// 2   # 128 px → 0% overlap
MIN_VALID_PIXELS = 10
RANDOM_SEED      = 42

OUT_ROOT = f"{BASE_DIR}/patches_alphaEarth_v02"
LC_JSON  = f"{BASE_DIR}/lc.json"

# ──────────────────────────────────────────────────────────────
# Load land cover metadata
# ──────────────────────────────────────────────────────────────
lc      = json.load(open(LC_JSON))
lc_df   = pd.DataFrame(lc)
lc_df["values_normalize"] = lc_df["values"]
lc_df["palette"]          = "#" + lc_df["palette"]

values      = lc_df["values"].to_list()
values_norm = lc_df["values_normalize"].to_list()
palette     = lc_df["palette"].to_list()
labels      = lc_df["label"].to_list()

dict_values  = {v: vn for v, vn in zip(values, values_norm)}
dict_label   = {vn: l  for vn, l  in zip(values_norm, labels)}
dict_palette = {vn: ImageColor.getrgb(p) for vn, p in zip(values_norm, palette)}

cmap           = ListedColormap(palette)
patches_legend = [mpatches.Patch(color=palette[i], label=labels[i]) for i in range(len(values))]

np.random.seed(RANDOM_SEED)


# ──────────────────────────────────────────────────────────────
# clip_lcz_to_embedding
# ──────────────────────────────────────────────────────────────

def clip_lcz_to_embedding(eu_lcz_path, embedding_src):
    """
    Clip the EU-wide LCZ raster to the embedding tile's extent,
    then reproject/resample it onto the embedding's exact pixel grid.

    Returns a (H, W) uint8 numpy array with the same shape, CRS,
    and transform as the embedding — ready to index with the same
    row/col coordinates as the embedding array.

    Why nearest-neighbour resampling:
        LCZ values are discrete class labels (1–17).  Any interpolation
        (bilinear, cubic) would create fractional values that don't map
        to valid LCZ classes.  Nearest-neighbour preserves integer labels.

    Memory-efficient:
        Only the window of the EU map that overlaps the embedding bounds
        is read from disk (+ a 10-pixel buffer for edge safety).
        The full EU raster is never loaded into RAM.
    """
    emb_crs       = embedding_src.crs
    emb_transform = embedding_src.transform
    emb_h         = embedding_src.height
    emb_w         = embedding_src.width
    emb_bounds    = embedding_src.bounds   # (left, bottom, right, top) in emb_crs

    with rio.open(eu_lcz_path) as lcz_src:
        lcz_crs = lcz_src.crs

        # Convert embedding bounds to LCZ map CRS so we can read
        # only the overlapping window
        if emb_crs != lcz_crs:
            bounds_in_lcz = transform_bounds(emb_crs, lcz_crs, *emb_bounds)
        else:
            bounds_in_lcz = emb_bounds

        # Read the overlapping window + 10-pixel safety buffer
        # (Window.expand() does not exist in rasterio — manual buffer instead)
        lcz_window = lcz_src.window(*bounds_in_lcz)
        col_off = max(0, lcz_window.col_off - 10)
        row_off = max(0, lcz_window.row_off - 10)
        col_end = min(lcz_src.width,  lcz_window.col_off + lcz_window.width  + 10)
        row_end = min(lcz_src.height, lcz_window.row_off + lcz_window.height + 10)
        lcz_window = Window(col_off, row_off, col_end - col_off, row_end - row_off)

        lcz_chunk       = lcz_src.read(1, window=lcz_window).astype(np.uint8)
        lcz_chunk_trans = lcz_src.window_transform(lcz_window)

    # Reproject the LCZ chunk onto the embedding pixel grid
    lcz_aligned = np.zeros((emb_h, emb_w), dtype=np.uint8)
    reproject(
        source=lcz_chunk,
        destination=lcz_aligned,
        src_transform=lcz_chunk_trans,
        src_crs=lcz_crs,
        dst_transform=emb_transform,
        dst_crs=emb_crs,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )
    return lcz_aligned


# ──────────────────────────────────────────────────────────────
# Patch helpers
# ──────────────────────────────────────────────────────────────

def sliding_window_coords(h, w, patch_size, stride):
    """Yield (min_y, max_y, min_x, max_x) for every valid window."""
    for min_y in range(0, h - patch_size + 1, stride):
        for min_x in range(0, w - patch_size + 1, stride):
            yield min_y, min_y + patch_size, min_x, min_x + patch_size


def is_valid_patch(lc_patch, min_valid_pixels):
    return int((lc_patch > 0).sum()) >= min_valid_pixels


def _patch_transform(emb_transform, min_y, min_x):
    """Shift the embedding origin to the top-left corner of this patch."""
    return rio.Affine(
        emb_transform.a, emb_transform.b,
        emb_transform.c + min_x * emb_transform.a,
        emb_transform.d, emb_transform.e,
        emb_transform.f + min_y * emb_transform.e,
    )


def save_image_patch(city, min_y, min_x, embedding_img,
                     max_y, max_x, emb_transform, emb_crs, out_dir):
    patch = embedding_img[min_y:max_y, min_x:max_x, :]
    if patch.size == 0:
        return None, None
    patch_t  = np.transpose(patch, (2, 0, 1)).astype("float32")
    patch_id = f"{city}_r{min_y}_c{min_x}"
    with rio.open(
        os.path.join(out_dir, f"{patch_id}.tif"), "w", driver="GTiff",
        count=patch_t.shape[0], width=patch_t.shape[2], height=patch_t.shape[1],
        dtype="float32", compress="lzw",
        transform=_patch_transform(emb_transform, min_y, min_x), crs=emb_crs,
        tiled=True, blockxsize=128, blockysize=128,
    ) as dst:
        dst.write(patch_t)
    return patch, patch_id


def save_lcz_patch(city, min_y, min_x, lc_image,
                   max_y, max_x, emb_transform, emb_crs,
                   dict_palette, out_dir):
    lc_patch = lc_image[min_y:max_y, min_x:max_x]
    patch_id = f"{city}_r{min_y}_c{min_x}"
    with rio.open(
        os.path.join(out_dir, f"{patch_id}.tif"), "w", driver="GTiff",
        count=1, width=lc_patch.shape[1], height=lc_patch.shape[0],
        dtype="uint8", compress="lzw",
        transform=_patch_transform(emb_transform, min_y, min_x), crs=emb_crs,
    ) as dst:
        dst.write(lc_patch, 1)
        dst.write_colormap(1, dict_palette)
    return lc_patch, patch_id


# ──────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────
for city, cfg in CITIES.items():
    print("\n" + "=" * 65)
    print(f"  CITY: {city.upper()}")
    print("=" * 65)

    out_dir_images = os.path.join(OUT_ROOT, "images")
    out_dir_lcz    = os.path.join(OUT_ROOT, "lcz")
    os.makedirs(out_dir_images, exist_ok=True)
    os.makedirs(out_dir_lcz,    exist_ok=True)

    # ── Load embedding ─────────────────────────────────────────
    embedding_src   = rio.open(cfg["embedding_raster"])
    embedding_image = embedding_src.read()                        # C, H, W
    embedding_img   = np.transpose(embedding_image, (1, 2, 0))   # H, W, C
    emb_transform   = embedding_src.transform
    emb_crs         = embedding_src.crs
    h, w            = embedding_src.height, embedding_src.width
    print(f"  Embedding shape   : {embedding_img.shape}  CRS={emb_crs}")

    # ── Clip EU LCZ to this embedding tile ────────────────────
    print(f"  Clipping EU LCZ → {city} embedding extent …")
    lc_image = clip_lcz_to_embedding(EU_LCZ_RASTER, embedding_src)
    embedding_src.close()

    uniques = np.unique(lc_image)
    uniques = uniques[uniques > 0]
    print(f"  LCZ classes found : {uniques.tolist()}")
    print(f"  LCZ aligned shape : {lc_image.shape}  (should match embedding H×W)")
    print(f"  Patch size        : {IMAGE_WIDTH}×{IMAGE_WIDTH}  stride={STRIDE} (50% overlap)")

    # ── Sliding window ─────────────────────────────────────────
    saved_count   = 0
    skipped_count = 0
    preview_imgs  = []

    for min_y, max_y, min_x, max_x in sliding_window_coords(h, w, IMAGE_WIDTH, STRIDE):

        # Gate 1: enough valid LCZ pixels
        if not is_valid_patch(lc_image[min_y:max_y, min_x:max_x], MIN_VALID_PIXELS):
            skipped_count += 1
            continue

        # Gate 2: no NaN in embedding
        if np.isnan(embedding_img[min_y:max_y, min_x:max_x, :]).any():
            skipped_count += 1
            continue

        result = save_image_patch(
            city, min_y, min_x, embedding_img,
            max_y, max_x, emb_transform, emb_crs, out_dir_images
        )
        if result[0] is None:
            skipped_count += 1
            continue
        patch, patch_id = result

        lc_patch, _ = save_lcz_patch(
            city, min_y, min_x, lc_image,
            max_y, max_x, emb_transform, emb_crs,
            dict_palette, out_dir_lcz
        )

        saved_count += 1
        if len(preview_imgs) < 50:
            preview_imgs.append((patch, lc_patch, patch_id))

    print(f"  Saved  : {saved_count} patches")
    print(f"  Skipped: {skipped_count} patches (nodata / NaN)")

    # ── Overview grid (up to 50 patches, 10 per row) ──────────
    if preview_imgs:
        n_cols = 10
        n_rows = (len(preview_imgs) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows * 2, n_cols,
                                 figsize=(n_cols * 2, n_rows * 4))
        if axes.ndim == 1:
            axes = axes.reshape(-1, n_cols)

        for idx, (patch, lc_patch, pid) in enumerate(preview_imgs):
            r, c = divmod(idx, n_cols)
            ax_i = axes[r * 2,     c]
            ax_l = axes[r * 2 + 1, c]
            rgb  = patch[:, :, [0, 1, 2]].astype(np.float32)
            p2, p98 = np.nanpercentile(rgb, (2, 98))
            rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
            ax_i.imshow(rgb); ax_i.axis("off"); ax_i.set_title(pid, fontsize=4)
            ax_l.imshow(lc_patch, cmap=cmap, interpolation="nearest", vmin=1, vmax=17)
            ax_l.axis("off")

        for idx in range(len(preview_imgs), n_rows * n_cols):
            r, c = divmod(idx, n_cols)
            axes[r * 2,     c].axis("off")
            axes[r * 2 + 1, c].axis("off")

        fig.suptitle(
            f"{city} — 50% overlap patches (showing {len(preview_imgs)}/{saved_count})",
            fontsize=12, y=1.01
        )
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_ROOT, f"{city}_patch_overview_lcz.png"),
                    dpi=80, bbox_inches="tight")
        plt.close(fig)
        print(f"  Preview saved → {OUT_ROOT}/{city}_patch_overview_lcz.png")

print("\n" + "=" * 65)
print("✅ ALL CITIES DONE!")
print("=" * 65)