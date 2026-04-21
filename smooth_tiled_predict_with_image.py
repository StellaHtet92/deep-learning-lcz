import os
import numpy as np
import rasterio
import tensorflow as tf
from keras.models import load_model
import matplotlib.pyplot as plt
from smooth_tiled_predictions_copy2 import predict_img_with_smooth_windowing
import geopandas as gpd
from rasterio.mask import mask
from shapely.geometry import mapping

# ── Custom objects needed to load model ───────────────────────────────────────
def jacard_coef(y_true, y_pred):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (intersection + 1.0) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection + 1.0)

def dice_loss(y_true, y_pred):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + 1.) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + 1.)

def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1. - tf.keras.backend.epsilon())
    cross_entropy = -y_true * tf.math.log(y_pred)
    weight = alpha * tf.pow(1 - y_pred, gamma)
    return tf.reduce_mean(tf.reduce_sum(weight * cross_entropy, axis=-1))

def total_loss(y_true, y_pred):
    return dice_loss(y_true, y_pred) + focal_loss(y_true, y_pred)

class MeanIoUMetric(tf.keras.metrics.MeanIoU):
    def __init__(self, num_classes, **kwargs):
        super().__init__(num_classes=num_classes, **kwargs)
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.argmax(y_true, axis=-1)
        y_pred = tf.argmax(y_pred, axis=-1)
        return super().update_state(y_true, y_pred, sample_weight)

# ── Configuration ─────────────────────────────────────────────────────────────
N_CLASSES    = 16        # update if your actual N_CLASSES differs
PATCH_SIZE   = 128
N_CHANNELS   = 64

# Label mapping from training — update these to match your actual mapping
#label_mapping = {1: 0, 2: 1, 4: 2, 5: 3, 6: 4, 8: 5, 9: 6, 10: 7, 11: 8, 12: 9, 13: 10, 14: 11, 15: 12, 17: 13}
#reverse_mapping = {0: 1, 1: 2, 2: 4, 3: 5, 4: 6, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 10: 13, 11: 14, 12: 15, 13: 17}
#reverse_mapping = {new: orig for orig, new in label_mapping.items()}

label_mapping = {1:0, 2:1, 3:2, 4:3, 5:4, 6:5, 8:6, 9:7, 10:8, 11:9, 12:10, 13:11, 14:12, 15:13, 16:14, 17:15}

reverse_mapping = {new: orig for orig, new in label_mapping.items()}
# ── Load model ────────────────────────────────────────────────────────────────
model = load_model(
    'Models from UBELIX/outputs_16042026/models_alphaEarth/model_final_alphaEarth_16042026.keras',
    custom_objects={
        'jacard_coef': jacard_coef,
        'total_loss': total_loss,
        'MeanIoUMetric': MeanIoUMetric
    }
)
print("Model loaded successfully")

# ── Load full image ───────────────────────────────────────────────────────────
IMAGE_PATH  = "AlphaEarth/big_images/AlphaEarth_2024_Zurich_secondPart-1.tif"   # ← change this
OUTPUT_PATH = 'Models from UBELIX/outputs_16042026/LCZ/MultiCities/predictions_alphaEarth_2024/Zurich/Zurich_AlphaEarth_2024–secondPart-1.tif'
os.makedirs('Models from UBELIX/outputs_16042026/LCZ/MultiCities/predictions_alphaEarth_2024/Zurich', exist_ok=True)

with rasterio.open(IMAGE_PATH) as src:
    image = src.read()                             # (bands, H, W)
    profile = src.profile

image = np.moveaxis(image, 0, -1).astype('float32')  # (H, W, 64)


# ── Prediction function ───────────────────────────────────────────────────────
def pred_func(patches):
    patches = np.array(patches)
    print(f"Input shape: {patches.shape}")          # should be (N, 128, 128, 64)
    result = model.predict(patches, verbose=0)
    print(f"Output shape: {result.shape}")          # should be (N, 128, 128, 17)
    return result

# ── Smooth tiled prediction ───────────────────────────────────────────────────
# ── After smooth tiled prediction ─────────────────────────────────────────────
predictions = predict_img_with_smooth_windowing(
    input_img=image,
    window_size=PATCH_SIZE,
    subdivisions=2,
    nb_classes=N_CLASSES,
    pred_func=pred_func
)

# ── Convert to class indices ──────────────────────────────────────────────────
predicted_labels = np.argmax(predictions, axis=-1)   # (H, W)

# ── Mask out nodata areas (where all input bands are 0) ───────────────────────
nodata_mask = np.all(image == 0, axis=-1)            # True where input was empty
predicted_labels[nodata_mask] = 255                  # 255 = nodata sentinel value

# ── Remap back to original LCZ values ────────────────────────────────────────
predicted_original = np.zeros_like(predicted_labels)
for new, orig in reverse_mapping.items():
    predicted_original[predicted_labels == new] = orig
predicted_original[predicted_labels == 255] = 0     # keep nodata as 0

print(f"Unique predicted LCZ classes: {np.unique(predicted_original)}")

# ── Save as GeoTIFF ───────────────────────────────────────────────────────────
profile.update(dtype=rasterio.uint8, count=1, compress='lzw', nodata=0)
with rasterio.open(OUTPUT_PATH, 'w', **profile) as dst:
    dst.write(predicted_original.astype(np.uint8), 1)

# ── Crop prediction to Bern polygon ──────────────────────────────────────────
CROP_PATH   = 'Dataset_032026/LCZ_Original/computed_extent/Zurich.shp'
CROPPED_PATH = OUTPUT_PATH.replace('.tif', '_cropped.tif')

bern_shp = gpd.read_file(CROP_PATH)

# Reproject shapefile to match raster CRS if needed
with rasterio.open(OUTPUT_PATH) as src:
    raster_crs = src.crs
    if bern_shp.crs != raster_crs:
        bern_shp = bern_shp.to_crs(raster_crs)
    
    geometries = [mapping(geom) for geom in bern_shp.geometry]
    cropped, cropped_transform = mask(src, geometries, crop=True, nodata=0)
    cropped_profile = src.profile.copy()

cropped_profile.update({
    'height':    cropped.shape[1],
    'width':     cropped.shape[2],
    'transform': cropped_transform,
    'nodata':    0,
})

with rasterio.open(CROPPED_PATH, 'w', **cropped_profile) as dst:
    dst.write(cropped.astype(np.uint8))

print(f"Cropped prediction saved → {CROPPED_PATH}")

# ── Visualise without nodata blocks ──────────────────────────────────────────
import json
import pandas as pd
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap

# ── Load palette from lc.json ─────────────────────────────────
lc      = json.load(open('lc.json'))
lc_df   = pd.DataFrame(lc)
lc_df["palette"] = "#" + lc_df["palette"]

# Build colormap ordered by LCZ value
# Only include classes present in label_mapping
colors  = []
ticks   = []
labels  = []

for lcz_val in sorted(label_mapping.keys()):
    row = lc_df[lc_df["values"] == lcz_val]
    if len(row) > 0:
        colors.append(row["palette"].values[0])
        ticks.append(lcz_val)
        labels.append(row["label"].values[0])

cmap = ListedColormap(colors)

# Map predicted_original values to colormap indices
# (imshow needs 0-based indices into the colormap)
plot_indexed = np.full_like(cropped, np.nan, dtype=float)
for i, lcz_val in enumerate(ticks):
    plot_indexed[cropped == lcz_val] = i
plot_indexed[cropped == 0] = np.nan   # nodata → transparent

# ── Plot ──────────────────────────────────────────────────────
plt.figure(figsize=(12, 12))
im = plt.imshow(plot_indexed, cmap=cmap, interpolation='none',
                vmin=0, vmax=len(ticks) - 1)

# Colorbar with class names
cbar = plt.colorbar(im, fraction=0.03, pad=0.04)
cbar.set_ticks(range(len(ticks)))
cbar.set_ticklabels([f"LCZ {v} — {l}" for v, l in zip(ticks, labels)], fontsize=7)

plt.title('LCZ Prediction - Zurich 2024')
plt.axis('off')
plt.tight_layout()
plt.savefig('Models from UBELIX/outputs_16042026/LCZ/MultiCities/predictions_alphaEarth_2024/Zurich/Zurich_AlphaEarth_2024_secondpart_1.png',
            dpi=300, bbox_inches='tight', transparent=True)
plt.show()