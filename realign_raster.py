import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE_DIR = "D:/DeepLearning/deep-learning-lcz"
lcz_path = f"{BASE_DIR}/Tessera/LCZ_Cities/LCZ_Zurich.tif"
image_path = f"{BASE_DIR}/AlphaEarth/Zurich_AlphaEarth.tif"
out_path = f"{BASE_DIR}/AlphaEarth/Zurich_AlphaEarth_aligned.tif"

# --------------------------------------------------
# Open LCZ (reference grid)
# --------------------------------------------------
with rasterio.open(lcz_path) as lcz:
    lcz_crs = lcz.crs
    lcz_transform = lcz.transform
    lcz_width = lcz.width
    lcz_height = lcz.height
    lcz_meta = lcz.meta.copy()

# --------------------------------------------------
# Open image and reproject
# --------------------------------------------------
with rasterio.open(image_path) as src:
    src_count = src.count
    src_dtype = src.dtypes[0]

    assert src_count == 64, "Input image must have 64 bands" 

    target = np.zeros((src_count, lcz_height, lcz_width), dtype=np.float32)

    for band in range(1, src_count + 1):
        src_array = src.read(band)  # Read band as numpy array

        reproject(
            source=src_array,
            destination=target[band - 1],
            src_transform=src.transform,  # explicitly pass transform
            src_crs=src.crs,
            dst_transform=lcz_transform,
            dst_crs=lcz_crs,
            src_nodata=src.nodata,
            dst_nodata=0,
            resampling=Resampling.bilinear
        )

        if band % 10 == 0:
            print(f"  Reprojected band {band}/{src_count}")

# --------------------------------------------------
# Sanity check before writing
# --------------------------------------------------
print(f"Target shape: {target.shape}")
print(f"Non-zero pixels: {np.count_nonzero(target)}")
print(f"Value range: [{target.min():.4f}, {target.max():.4f}]")

# --------------------------------------------------
# Write output GeoTIFF
# --------------------------------------------------
out_meta = lcz_meta.copy()
out_meta.update({
    "count": src_count,
    "dtype": "float32",
    "nodata": 0,
    "compress": "lzw"
})

with rasterio.open(out_path, "w", **out_meta) as dst:
    dst.write(target)

print(f"✅ Saved aligned image: {out_path}")