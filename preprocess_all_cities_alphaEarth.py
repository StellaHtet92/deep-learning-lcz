"""
preprocess_all_cities.py
────────────────────────
Generates 128×128 image patches (embedding + LCZ label) for multiple cities.
Patch filenames include the city name, e.g.:  Bern_10_3.tif
                                               Basel_2_17.tif
Output structure:
    patches/
        images/   ← embedding patches   (float32, N bands)
        lcz/      ← land cover patches  (uint8,   1 band)
"""

import os
import json
import numpy as np
import rasterio as rio
import matplotlib.pyplot as plt
import pandas as pd
from rasterio.windows import Window
from matplotlib.colors import ListedColormap
from PIL import ImageColor
import matplotlib.patches as mpatches

# ──────────────────────────────────────────────────────────────
# CONFIGURATION — edit paths per city
# ──────────────────────────────────────────────────────────────
BASE_DIR = "D:/DeepLearning/deep-learning-lcz"

CITIES = {
    "Bern": {
        "lcz_raster":       f"{BASE_DIR}/WUDAPT_LCZ_Bern_10m.tif",#f"{BASE_DIR}/Tessera/LCZ_Cities/LCZ_Bern.tif",
        "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Bern_AlphaEarth_aligned_fixed.tif",
    },
    #"Basel": {
    #    "lcz_raster":       f"{BASE_DIR}/Tessera/LCZ_Cities/LCZ_Basel.tif",
    #    "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Basel_AlphaEarth_aligned_fixed.tif",
    #},
    #"Zurich": {
    #    "lcz_raster":       f"{BASE_DIR}/Tessera/LCZ_Cities/LCZ_Zurich.tif",
    #    "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Zurich_AlphaEarth_aligned_fixed.tif",
    #},
    #"Geneva": {
    #    "lcz_raster":       f"{BASE_DIR}/Tessera/LCZ_Cities/LCZ_Geneva.tif",
    #    "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Geneva_AlphaEarth_aligned_fixed.tif",
    #},
    #"Lucern": {
    #    "lcz_raster":       f"{BASE_DIR}/Tessera/LCZ_Cities/LCZ_Laucern.tif",
    #    "embedding_raster": f"{BASE_DIR}/AlphaEarth/aligned/Laucern_AlphaEarth_aligned_fixed.tif",
    #},
}

# Patch settings
IMAGE_WIDTH   = 128       # pixels (square patch)
IMAGE_PER_LC  = 40        # patches sampled per LCZ class
RANDOM_SEED   = 42

# Output root
OUT_ROOT      = f"{BASE_DIR}/patches_alphaEarth"
LC_JSON       = f"{BASE_DIR}/lc.json"   # ← your land cover class JSON

# ──────────────────────────────────────────────────────────────
# Load land cover metadata (shared across cities)
# ──────────────────────────────────────────────────────────────
lc      = json.load(open(LC_JSON))
lc_df   = pd.DataFrame(lc)
lc_df["values_normalize"] = lc_df["values"]
lc_df["palette"]          = "#" + lc_df["palette"]

values      = lc_df["values"].to_list()
values_norm = lc_df["values_normalize"].to_list()
palette     = lc_df["palette"].to_list()
labels      = lc_df["label"].to_list()

dict_values   = {v: vn for v, vn in zip(values, values_norm)}
dict_label    = {vn: l  for vn, l  in zip(values_norm, labels)}
dict_palette  = {vn: ImageColor.getrgb(p) for vn, p in zip(values_norm, palette)}

cmap    = ListedColormap(palette)
patches = [mpatches.Patch(color=palette[i], label=labels[i]) for i in range(len(values))]
legend  = {"handles": patches, "bbox_to_anchor": (1.05, 1), "loc": 2, "borderaxespad": 0.0}

np.random.seed(RANDOM_SEED)

# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────
def sample_patch_coords(lc_image, image_width, image_per_lc, uniques):
    """
    For each LCZ class, sample up to `image_per_lc` pixel centres
    that are at least image_width/2 away from the image border.
    Returns dict: {lc_value: [[min_y, max_y, min_x, max_x], ...]}
    """
    half = image_width // 2
    coords_dict = {}

    for lc_val in uniques:
        coords        = np.argwhere(lc_image == lc_val)
        h, w          = lc_image.shape

        coords_filter = [
            c for c in coords
            if c[0] - half >= 0 and c[0] + half <= h
            and c[1] - half >= 0 and c[1] + half <= w
        ]
        coords_dict[lc_val] = []

        if len(coords_filter) > 0:
            n      = min(image_per_lc, len(coords_filter))
            sample = np.random.choice(len(coords_filter), size=n, replace=False)
            for idx in sample:
                c = coords_filter[idx]
                coords_dict[lc_val].append([
                    int(c[0] - half), int(c[0] + half),
                    int(c[1] - half), int(c[1] + half),
                ])

    return coords_dict


def save_image_patch(city, lc_val, patch_idx, image_arr, min_y, max_y, min_x, max_x,
                     embedding_src, out_dir_images):
    """Extract and save one embedding patch as float32 GeoTIFF."""
    patch = image_arr[min_y:max_y, min_x:max_x, :]           # H,W,C
    if patch.size == 0:
        return
    patch_t   = np.transpose(patch, (2, 0, 1)).astype("float32")  # C,H,W
    patch_id  = f"{city}_{lc_val}_{patch_idx}"
    out_path  = os.path.join(out_dir_images, f"{patch_id}.tif")

    window    = Window.from_slices((min_y, max_y), (min_x, max_x))
    transform = embedding_src.window_transform(window)

    with rio.open(
        out_path, "w", driver="GTiff",
        count=patch_t.shape[0], width=patch_t.shape[2], height=patch_t.shape[1],
        dtype="float32", compress="lzw",
        transform=transform, crs=embedding_src.crs,
        tiled=True, blockxsize=128, blockysize=128,
    ) as dst:
        dst.write(patch_t)

    return patch, patch_id


def save_lcz_patch(city, lc_val, patch_idx, lc_image, min_y, max_y, min_x, max_x,
                   embedding_src, dict_palette, out_dir_lcz):
    """Extract and save one LCZ label patch as uint8 GeoTIFF."""
    lc_patch  = lc_image[min_y:max_y, min_x:max_x]
    patch_id  = f"{city}_{lc_val}_{patch_idx}"
    out_path  = os.path.join(out_dir_lcz, f"{patch_id}.tif")

    window    = Window.from_slices((min_y, max_y), (min_x, max_x))
    transform = embedding_src.window_transform(window)

    with rio.open(
        out_path, "w", driver="GTiff",
        count=1, width=lc_patch.shape[1], height=lc_patch.shape[0],
        dtype="uint8", compress="lzw",
        transform=transform, crs=embedding_src.crs,
    ) as dst:
        dst.write(lc_patch, 1)
        dst.write_colormap(1, dict_palette)

    return lc_patch, patch_id


# ──────────────────────────────────────────────────────────────
# Main loop — iterate over cities
# ──────────────────────────────────────────────────────────────
for city, cfg in CITIES.items():
    print("\n" + "=" * 65)
    print(f"  CITY: {city.upper()}")
    print("=" * 65)

    # All cities share the same output folders
    out_dir_images = os.path.join(OUT_ROOT, "images")
    out_dir_lcz    = os.path.join(OUT_ROOT, "lcz")
    os.makedirs(out_dir_images, exist_ok=True)
    os.makedirs(out_dir_lcz,    exist_ok=True)

    # ── Load LCZ raster ──────────────────────────────────────
    lc_src   = rio.open(cfg["lcz_raster"])
    lc_image = lc_src.read()[0]
    lc_src.close()

    # Remap values (identity here, extend if needed)
    for _, row in lc_df.iterrows():
        lc_image[lc_image == row["values"]] = row["values"]

    uniques = np.unique(lc_image)
    uniques = uniques[uniques > 0]   # remove nodata (0)
    print(f"  LCZ classes found: {uniques.tolist()}")

    # ── Load embedding raster ─────────────────────────────────
    embedding_src   = rio.open(cfg["embedding_raster"])
    embedding_image = embedding_src.read()                            # C,H,W
    embedding_img   = np.transpose(embedding_image, (1, 2, 0))       # H,W,C
    print(f"  Embedding shape : {embedding_img.shape}")
    print(f"  LCZ shape       : {lc_image.shape}")

    # ── Sample patch coordinates ──────────────────────────────
    coords_dict = sample_patch_coords(lc_image, IMAGE_WIDTH, IMAGE_PER_LC, uniques)
    total_patches = sum(len(v) for v in coords_dict.values())
    print(f"  Total patches   : {total_patches}")

    # ── Save patches + preview grid ──────────────────────────
    fig_img, axes_img = plt.subplots(
        len(uniques), IMAGE_PER_LC,
        figsize=(3 * IMAGE_PER_LC, 3 * len(uniques))
    )
    fig_lcz, axes_lcz = plt.subplots(
        len(uniques), IMAGE_PER_LC,
        figsize=(3 * IMAGE_PER_LC, 3 * len(uniques))
    )
    # Make axes always 2D
    if len(uniques) == 1:
        axes_img = np.expand_dims(axes_img, 0)
        axes_lcz = np.expand_dims(axes_lcz, 0)

    saved_count = 0

    for row_idx, lc_val in enumerate(uniques):
        coords_list = coords_dict.get(lc_val, [])

        for col_idx, (min_y, max_y, min_x, max_x) in enumerate(coords_list):
            patch_idx = col_idx + 1

            # Save embedding patch
            result = save_image_patch(
                city, lc_val, patch_idx,
                embedding_img, min_y, max_y, min_x, max_x,
                embedding_src, out_dir_images
            )
            if result is None:
                continue
            patch, patch_id = result

            # Save LCZ patch
            lc_patch, _ = save_lcz_patch(
                city, lc_val, patch_idx,
                lc_image, min_y, max_y, min_x, max_x,
                embedding_src, dict_palette, out_dir_lcz
            )

            saved_count += 1

            # Preview: embedding (RGB from first 3 bands)
            ax_i = axes_img[row_idx, col_idx] if col_idx < IMAGE_PER_LC else None
            if ax_i is not None:
                rgb = patch[:, :, [0, 1, 2]].astype(np.float32)
                p2, p98 = np.nanpercentile(rgb, (2, 98))
                rgb = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
                ax_i.imshow(rgb)
                ax_i.axis("off")
                ax_i.set_title(f"{patch_id}", fontsize=6)

            # Preview: LCZ
            ax_l = axes_lcz[row_idx, col_idx] if col_idx < IMAGE_PER_LC else None
            if ax_l is not None:
                ax_l.imshow(lc_patch, cmap=cmap, interpolation="nearest", vmin=1, vmax=17)
                ax_l.axis("off")
                ax_l.set_title(f"{patch_id}", fontsize=6)

        # Hide unused subplot columns
        for col_idx in range(len(coords_list), IMAGE_PER_LC):
            axes_img[row_idx, col_idx].axis("off")
            axes_lcz[row_idx, col_idx].axis("off")

    embedding_src.close()

    # Save preview figures
    fig_img.suptitle(f"{city} — Embedding Patches", fontsize=14, y=1.01)
    fig_img.tight_layout()
    fig_img.savefig(os.path.join(OUT_ROOT, f"{city}_preview_images.png"),
                    dpi=80, bbox_inches="tight")
    plt.close(fig_img)

    fig_lcz.suptitle(f"{city} — LCZ Patches", fontsize=14, y=1.01)
    fig_lcz.tight_layout()
    fig_lcz.savefig(os.path.join(OUT_ROOT, f"{city}_preview_lcz.png"),
                    dpi=80, bbox_inches="tight")
    plt.close(fig_lcz)

    print(f"  ✅ Saved {saved_count} patch pairs → {OUT_ROOT}/images/ & lcz/")

print("\n" + "=" * 65)
print("✅ ALL CITIES DONE!")
print("=" * 65)
