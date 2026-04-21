import os
import glob
import numpy as np
import rasterio
from smooth_tiled_predictions_copy2 import predict_img_with_smooth_windowing
from keras.models import load_model
import tensorflow as tf

# ---------------- CONFIG ----------------
BASE_DIR = "D:/DeepLearning/deep-learning-lcz"
year = 2025
PATCH_SIZE = 128
N_CLASSES = 16

CITIES = {
    #"Zurich": "LCZ_Zurich.tif",
    #"Bern": "LCZ_Bern.tif",
    #"Laussane": "LCZ_Laucern.tif",
    "Geneva": "LCZ_Geneva.tif",
    #"Basel": "LCZ_Basel.tif"
}

TILES_DIR_TEMPLATE = f"{BASE_DIR}/AlphaEarth/big_images/{{city}}"
OUTPUT_DIR = f"{BASE_DIR}/Models from UBELIX/outputs_16042026/LCZ/MultiCities/predictions_alphaEarth_2025/{{city}}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

label_mapping = {
    1:0, 2:1, 3:2, 4:3, 5:4, 6:5, 8:6, 9:7, 10:8, 11:9,
    12:10, 13:11, 14:12, 15:13, 16:14, 17:15
}

# Reverse mapping: from training index back to original LCZ values
reverse_mapping = {new: orig for orig, new in label_mapping.items()}

# ---------------- LOAD MODEL ----------------
model = load_model(
    f'{BASE_DIR}/Models from UBELIX/outputs_16042026/models_alphaEarth/model_final_alphaEarth_16042026.keras',
    custom_objects={
        'jacard_coef': lambda y_true, y_pred: tf.reduce_sum(y_true*y_pred),
        'total_loss': lambda y_true, y_pred: tf.reduce_sum(y_true*y_pred),
        'MeanIoUMetric': tf.keras.metrics.MeanIoU
    }
)

def pred_func(patches):
    patches = np.array(patches)
    return model.predict(patches, verbose=0)

# ---------------- PROCESS SINGLE TILE ----------------
import glob

def process_city_tiles(city_name):
    print(f"\n{'='*60}")
    print(f"Processing city tiles: {city_name}")
    print(f"{'='*60}")

    tiles_dir = f"{BASE_DIR}/AlphaEarth/big_images/{city_name}"  # folder with tiles
    tile_paths = sorted(glob.glob(os.path.join(tiles_dir, "*.tif")))

    if len(tile_paths) == 0:
        print(f"⚠ No tiles found for {city_name} in {tiles_dir}")
        return False

    for tile_path in tile_paths:
        try:
            # Load tile

            with rasterio.open(tile_path) as src:
                tile_data = np.moveaxis(src.read(), 0, -1).astype('float32')
                profile = src.profile

            print(f"Tile shape: {tile_data.shape} | Tile: {os.path.basename(tile_path)}")

            # Predict using patches
            predictions = predict_img_with_smooth_windowing(
                input_img=tile_data,
                window_size=PATCH_SIZE,
                subdivisions=2,
                nb_classes=N_CLASSES,
                pred_func=pred_func
            )

            predicted_labels = np.argmax(predictions, axis=-1)

            # Mask nodata (if all channels zero)
            nodata_mask = np.all(tile_data == 0, axis=-1)
            predicted_labels[nodata_mask] = 0

            # Map back to original LCZ values
            predicted_original = np.zeros_like(predicted_labels)
            for new, orig in reverse_mapping.items():
                predicted_original[predicted_labels == new] = orig
            predicted_original[predicted_labels == 0] = 0

            # Save GeoTIFF
            OUTPUT_TIFF = os.path.join(OUTPUT_DIR, f"{city_name}/prediction_LCZ_{city_name}_{os.path.basename(tile_path)}")
            profile.update(dtype=rasterio.uint8, count=1)
            os.makedirs(os.path.dirname(OUTPUT_TIFF), exist_ok=True)
            with rasterio.open(OUTPUT_TIFF, 'w', **profile) as dst:
                dst.write(predicted_original.astype(np.uint8), 1)

            print(f"✅ Saved tile prediction: {OUTPUT_TIFF}")

        except Exception as e:
            print(f"❌ Error processing tile {tile_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    return True
# ---------------- MAIN LOOP ----------------
for city in CITIES.keys():
    tiles_dir = TILES_DIR_TEMPLATE.format(city=city)

    if not os.path.exists(tiles_dir):
        print(f"⚠ Tiles folder not found: {tiles_dir}")
        continue

    success = process_city_tiles(city)
    if success:
        print(f"✅ Finished processing all tiles for {city}")
    else:
        print(f"❌ Failed to process tiles for {city}")