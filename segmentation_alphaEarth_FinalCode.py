"""
Semantic Segmentation with dynamic label mapping - AlphaEarth Embeddings
Classes are discovered automatically from the label patches.

IMPORTANT: This version does NOT normalize the image data because these are
embedding datasets where pixel values have semantic meaning.

CORRECTED VERSION - Fixed bugs:
- Fixed pandas import
- Fixed label remapping logic
- Added proper directory creation
- Removed duplicate code
- Added error handling
- NO DATA NORMALIZATION (embeddings preserved)
"""

import os
import json
import random
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
import rasterio
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap

# Import custom model
from attention_unet_model import attention_unet_model, jacard_coef

os.environ['SM_FRAMEWORK'] = 'tf.keras'

# ── Configuration ─────────────────────────────────────────────
BASE_DIR = "D:/DeepLearning/deep-learning-lcz"
IMAGE_DIR  = f"{BASE_DIR}/patches_alphaEarth/images"
LABEL_DIR  = f"{BASE_DIR}/patches_alphaEarth/lcz"
PATCH_SIZE = 128
N_CHANNELS = 64
BATCH_SIZE = 8
EPOCHS     = 200
LEARNING_RATE = 1e-3  # Higher LR for embeddings

LCZ_NAMES = {
    1: "Compact high-rise",    2: "Compact mid-rise",   3: "Compact low-rise",
    4: "Open high-rise",       5: "Open mid-rise",      6: "Open low-rise",
    7: "Lightweight low-rise", 8: "Large low-rise",     9: "Sparsely built",
   10: "Heavy industry",      11: "Dense trees",       12: "Scattered trees",
   13: "Bush/scrub",          14: "Low plants",        15: "Bare rock/paved",
   16: "Bare soil/sand",      17: "Water",
}

# Create output directories
os.makedirs(f'{BASE_DIR}/outputs_publications/predictions_alphaEarth', exist_ok=True)
os.makedirs(f'{BASE_DIR}/outputs_publications/models_alphaEarth', exist_ok=True)
os.makedirs(f'{BASE_DIR}/outputs_publications/test_dataset_alphaEarth', exist_ok=True)

print("="*60)
print("SEMANTIC SEGMENTATION - LCZ CLASSIFICATION (ALPHA EARTH)")
print("="*60)
print("\n⚠️  EMBEDDING MODE: Pixel values preserved (no normalization)")

# ── 1. Load image + label patches together by matched filename ─
print("\n[1/9] Loading image and label patches...")
image_dataset = []
label_dataset = []
skipped = []

# Get sorted list of image files
image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.tif', '.tiff'))])
label_files = set(os.listdir(LABEL_DIR))  # use set for O(1) lookup

print(f"Found {len(image_files)} image files")

for i, fname in enumerate(image_files):
    if (i + 1) % 100 == 0:
        print(f"  Processing {i + 1}/{len(image_files)}...")
    
    # Skip if matching label doesn't exist
    if fname not in label_files:
        print(f"  ⚠ Skipping {fname} — no matching label")
        skipped.append(fname)
        continue

    try:
        # Load image patch
        with rasterio.open(os.path.join(IMAGE_DIR, fname)) as src:
            patch = np.moveaxis(src.read(), 0, -1).astype('float32')

        # Skip wrong size
        if patch.shape != (PATCH_SIZE, PATCH_SIZE, N_CHANNELS):
            print(f"  ⚠ Skipping {fname} — image shape {patch.shape}")
            skipped.append(fname)
            continue

        # Load label patch
        with rasterio.open(os.path.join(LABEL_DIR, fname)) as src:
            label = src.read(1)

        # Skip wrong size
        if label.shape != (PATCH_SIZE, PATCH_SIZE):
            print(f"  ⚠ Skipping {fname} — label shape {label.shape}")
            skipped.append(fname)
            continue

        # Both valid — keep
        image_dataset.append(patch)
        label_dataset.append(label)
        
    except Exception as e:
        print(f"  ⚠ Error loading {fname}: {e}")
        skipped.append(fname)
        continue

print(f"\n✅ Loaded:  {len(image_dataset)} patch pairs")
print(f"⚠  Skipped: {len(skipped)} patches")

if len(image_dataset) == 0:
    raise ValueError("No valid patches loaded! Check your data directories.")

assert len(image_dataset) == len(label_dataset), "Mismatched image/label count"

# ── 2. Convert to numpy arrays FIRST ──────────────────────────
print("\n[2/9] Converting to numpy arrays...")
image_dataset = np.array(image_dataset, dtype=np.float32)
label_dataset = np.array(label_dataset, dtype=np.int32)

print(f"Images shape: {image_dataset.shape}")
print(f"Labels shape: {label_dataset.shape}")

# Display embedding statistics
print(f"\n📊 Embedding Statistics:")
print(f"  Min value:  {image_dataset.min():.4f}")
print(f"  Max value:  {image_dataset.max():.4f}")
print(f"  Mean value: {image_dataset.mean():.4f}")
print(f"  Std dev:    {image_dataset.std():.4f}")

# ── 3. Build label mapping DYNAMICALLY ───────────────────────
print("\n[3/9] Building dynamic label mapping...")
raw_classes = np.unique(label_dataset)
raw_classes = raw_classes[raw_classes > 0]  # strip nodata (0)

if len(raw_classes) == 0:
    raise ValueError("No valid classes found in labels!")

label_mapping = {int(cls): idx for idx, cls in enumerate(raw_classes)}
reverse_mapping = {idx: int(cls) for cls, idx in label_mapping.items()}
N_CLASSES = len(label_mapping)

print(f"\n{'='*60}")
print(f"Classes found in patches: {raw_classes.tolist()}")
print(f"N_CLASSES (dynamic):      {N_CLASSES}")
print(f"\nLabel mapping (LCZ → index):")
for lcz_val, idx in label_mapping.items():
    print(f"  LCZ {lcz_val:2d} → idx {idx:2d}  ({LCZ_NAMES.get(lcz_val, 'Unknown')})")
print(f"{'='*60}\n")

# ── 4. Remap labels → 0-based indices ────────────────────────
print("[4/9] Remapping labels to 0-based indices...")
labels_remapped = np.zeros_like(label_dataset, dtype=np.uint8)
for lcz_val, idx in label_mapping.items():
    labels_remapped[label_dataset == lcz_val] = idx

# Convert to categorical
labels_cat = to_categorical(
    np.expand_dims(labels_remapped, -1), num_classes=N_CLASSES
)
print(f"Categorical labels shape: {labels_cat.shape}")

# ── 5. NO NORMALIZATION - Embeddings preserved ────────────────
print("\n[5/9] Data preprocessing...")
print("⚠️  SKIPPING NORMALIZATION - Embedding values preserved")
print("   Embedding datasets have semantic meaning in their values")

# ── 6. Train/test split ───────────────────────────────────────
print("\n[6/9] Splitting into train/test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    image_dataset, labels_cat, test_size=0.20, random_state=42, shuffle=True
)
print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"Memory usage: ~{(X_train.nbytes + y_train.nbytes) / 1e9:.2f} GB")

# Save test split + mapping for inference
np.save(f'{BASE_DIR}/outputs_publications/test_dataset_alphaEarth/X_test_alphaEarth.npy', X_test)
np.save(f'{BASE_DIR}/outputs_publications/test_dataset_alphaEarth/y_test_alphaEarth.npy', y_test)
np.save(f'{BASE_DIR}/outputs_publications/test_dataset_alphaEarth/label_mapping_alphaEarth.npy', label_mapping)
print("✅ Test split + label mapping saved to 'outputs_publications/test_dataset_alphaEarth/'")

# ── 7. Define loss functions & metrics ────────────────────────
print("\n[7/9] Setting up loss functions and metrics...")

def dice_loss(y_true, y_pred, smooth=1.0):
    """Dice loss for handling class imbalance"""
    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2])
    union = tf.reduce_sum(y_true + y_pred, axis=[1, 2])
    return 1.0 - tf.reduce_mean((2. * intersection + smooth) / (union + smooth))

def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.25):
    """Focal loss for focusing on hard examples"""
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(),
                               1. - tf.keras.backend.epsilon())
    weight = alpha * tf.pow(1.0 - y_pred, gamma)
    return tf.reduce_mean(tf.reduce_sum(-y_true * tf.math.log(y_pred) * weight, axis=-1))

def total_loss(y_true, y_pred):
    """Combined Dice + Focal loss"""
    return dice_loss(y_true, y_pred) + focal_loss(y_true, y_pred)

class MeanIoUMetric(tf.keras.metrics.MeanIoU):
    """Custom MeanIoU metric that works with one-hot encoded labels"""
    def __init__(self, num_classes, **kwargs):
        super().__init__(num_classes=num_classes, **kwargs)
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.argmax(y_true, axis=-1)
        y_pred = tf.argmax(y_pred, axis=-1)
        return super().update_state(y_true, y_pred, sample_weight)

# ── 8. Build and compile model ────────────────────────────────
print("\n[8/9] Building Attention U-Net model...")
model = attention_unet_model(
    n_classes=N_CLASSES,
    IMG_HEIGHT=PATCH_SIZE,
    IMG_WIDTH=PATCH_SIZE,
    IMG_CHANNELS=N_CHANNELS
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss=total_loss,
    metrics=['accuracy', jacard_coef, MeanIoUMetric(N_CLASSES, name='mean_iou')]
)

print("\n" + "="*60)
model.summary()
print("="*60)

# Save hyperparameters
hyperparams = {
    'patch_size': PATCH_SIZE,
    'n_channels': N_CHANNELS,
    'n_classes': N_CLASSES,
    'batch_size': BATCH_SIZE,
    'epochs': EPOCHS,
    'learning_rate': LEARNING_RATE,
    'data_type': 'embeddings',
    'normalized': False,
    'label_mapping': {int(k): int(v) for k, v in label_mapping.items()},
    'train_samples': len(X_train),
    'test_samples': len(X_test)
}

with open(f'{BASE_DIR}/outputs_publications/models_alphaEarth/hyperparameters_alphaEarth.json', 'w') as f:
    json.dump(hyperparams, f, indent=2)
print("\n✅ Hyperparameters saved to 'outputs_publications/models_alphaEarth/hyperparameters_alphaEarth.json'")

# ── 9. Train model ────────────────────────────────────────────
print("\n[9/9] Training model...")
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        f'{BASE_DIR}/outputs_publications/models_alphaEarth/best_attention_unet_alphaEarth.keras',
        monitor='val_mean_iou',
        mode='max',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_mean_iou',
        mode='max',
        patience=20,
        verbose=1,
        restore_best_weights=True
    ),
    tf.keras.callbacks.CSVLogger(
        f'{BASE_DIR}/outputs_publications/models_alphaEarth/training_log_alphaEarth_200epochs.csv',
        append=False
    )
]

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    verbose=1,
    validation_data=(X_test, y_test),
    shuffle=True,
    callbacks=callbacks
)

model.save(f'{BASE_DIR}/outputs_publications/models_alphaEarth/attention_unet_final_alphaEarth_200Epochs.keras')
print("\n✅ Final model saved to 'outputs_publications/models_alphaEarth/attention_unet_final_alphaEarth_200Epochs.keras'")

# ── 10. Plot training curves ──────────────────────────────────
print("\nGenerating visualizations...")

def plot_history(h):
    """Plot training history"""
    epochs = range(1, len(h.history['mean_iou']) + 1)
    
    plt.figure(figsize=(15, 5))
    
    # IoU plot
    plt.subplot(1, 3, 1)
    plt.plot(epochs, h.history['mean_iou'], 'b-', label='Train IoU', linewidth=2)
    plt.plot(epochs, h.history['val_mean_iou'], 'r-', label='Val IoU', linewidth=2)
    plt.title('Mean IoU (AlphaEarth)', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('IoU', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Loss plot
    plt.subplot(1, 3, 2)
    plt.plot(epochs, h.history['loss'], 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, h.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    plt.title('Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Accuracy plot
    plt.subplot(1, 3, 3)
    plt.plot(epochs, h.history['accuracy'], 'b-', label='Train Acc', linewidth=2)
    plt.plot(epochs, h.history['val_accuracy'], 'r-', label='Val Acc', linewidth=2)
    plt.title('Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{BASE_DIR}/outputs_publications/models_alphaEarth/training_curves_alphaEarth_200Epochs.png', dpi=300, bbox_inches='tight')
    print("✅ Training curves saved to 'outputs_publications/models_alphaEarth/training_curves_alphaEarth_200Epochs.png'")
    plt.close()

plot_history(history)

# ── 11. Evaluate on test set ──────────────────────────────────
print("\n" + "="*60)
print("EVALUATION ON TEST SET")
print("="*60)

def remap_to_original(arr):
    """Remap predicted indices back to original LCZ values"""
    result = np.zeros_like(arr, dtype=np.int32)
    for idx, lcz_val in reverse_mapping.items():
        result[arr == idx] = lcz_val
    return result

# Predict on test set
print("\nGenerating predictions...")
y_pred = model.predict(X_test, batch_size=BATCH_SIZE, verbose=1)
y_pred_argmax = np.argmax(y_pred, axis=-1)
y_test_argmax = np.argmax(y_test, axis=-1)

# Ensure valid range
y_pred_argmax = np.clip(y_pred_argmax, 0, N_CLASSES - 1)
y_test_argmax = np.clip(y_test_argmax, 0, N_CLASSES - 1)

# Calculate Mean IoU
iou = tf.keras.metrics.MeanIoU(num_classes=N_CLASSES)
iou.update_state(y_test_argmax, y_pred_argmax)
mean_iou = iou.result().numpy()
print(f"\n{'='*60}")
print(f"MEAN IoU = {mean_iou:.4f}")
print(f"{'='*60}")

# Per-class IoU
print(f"\nPer-class IoU:")
print(f"{'='*60}")
iou_matrix = iou.total_cm.numpy()
per_class_ious = []

for idx in range(N_CLASSES):
    lcz_val = reverse_mapping[idx]
    tp = iou_matrix[idx, idx]
    fp = iou_matrix[:, idx].sum() - tp
    fn = iou_matrix[idx, :].sum() - tp
    class_iou = tp / (tp + fp + fn + 1e-7)
    per_class_ious.append(class_iou)
    
    lcz_name = LCZ_NAMES.get(lcz_val, 'Unknown')
    print(f"  idx {idx:2d} → LCZ {lcz_val:2d} ({lcz_name:<22s}): IoU={class_iou:.4f}")

print(f"{'='*60}\n")

# Save evaluation results
eval_results = {
    'mean_iou': float(mean_iou),
    'data_type': 'embeddings',
    'normalized': False,
    'per_class_iou': {
        int(reverse_mapping[idx]): float(iou) 
        for idx, iou in enumerate(per_class_ious)
    }
}

with open(f'{BASE_DIR}/outputs_publications/models_alphaEarth/evaluation_results_alphaEarth_200Epochs.json', 'w') as f:
    json.dump(eval_results, f, indent=2)
print("✅ Evaluation results saved to 'outputs_publications/models_alphaEarth/evaluation_results_alphaEarth_200Epochs.json'")

# ── 12. Generate prediction visualizations ───────────────────
print("\nGenerating prediction visualizations...")

# Load color palette if available
try:
    with open('lc.json', 'r') as f:
        lc = json.load(f)
    lc_df = pd.DataFrame(lc)
    lc_df["palette"] = "#" + lc_df["palette"]
    
    # Build colormap ordered by LCZ value
    colors = []
    ticks = []
    labels_list = []
    
    for lcz_val in sorted(label_mapping.keys()):
        row = lc_df[lc_df["values"] == lcz_val]
        if len(row) > 0:
            colors.append(row["palette"].values[0])
            ticks.append(lcz_val)
            labels_list.append(row["label"].values[0])
    
    cmap = ListedColormap(colors)
    use_custom_cmap = True
    print("✅ Loaded custom color palette from lc.json")
    
except Exception as e:
    print(f"⚠ Could not load lc.json: {e}")
    print("  Using default colormap instead")
    cmap = 'tab20'
    use_custom_cmap = False

# Select random test samples
n_samples = min(5, len(X_test))
test_indices = random.sample(range(len(X_test)), n_samples)

for sample_num, test_idx in enumerate(test_indices):
    test_img = X_test[test_idx]
    
    # Create RGB display image from first 3 embedding channels
    # For embeddings, we just visualize the first 3 channels as RGB
    display_img = test_img[:, :, [0, 1, 2]]
    # Simple contrast stretch for visualization only (not used in training)
    display_img = (display_img - display_img.min()) / (display_img.max() - display_img.min() + 1e-8)
    
    # Get ground truth and prediction (in original LCZ values)
    gt_display = remap_to_original(y_test_argmax[test_idx])
    pred_display = remap_to_original(
        np.argmax(model.predict(np.expand_dims(test_img, 0), verbose=0), axis=-1)[0]
    )
    
    # Plot
    plt.figure(figsize=(16, 5))
    
    plt.subplot(131)
    plt.title('Input (Embed Ch 0-2)', fontsize=12, fontweight='bold')
    plt.imshow(display_img)
    plt.axis('off')
    
    plt.subplot(132)
    plt.title('Ground Truth', fontsize=12, fontweight='bold')
    plt.imshow(gt_display, cmap=cmap, vmin=1, vmax=17)
    plt.axis('off')
    
    plt.subplot(133)
    plt.title('Prediction', fontsize=12, fontweight='bold')
    plt.imshow(pred_display, cmap=cmap, vmin=1, vmax=17)
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{BASE_DIR}/outputs_publications/models_alphaEarth/prediction_alphaEarth_200Epochs_sample_{sample_num+1}.png', 
                dpi=300, bbox_inches='tight')
    plt.close()

print(f"✅ Saved {n_samples} prediction samples to 'outputs_publications/models_alphaEarth/'")

# Create detailed visualization with colorbar
if use_custom_cmap:
    test_idx = random.randint(0, len(X_test) - 1)
    test_img = X_test[test_idx]
    pred_display = remap_to_original(
        np.argmax(model.predict(np.expand_dims(test_img, 0), verbose=0), axis=-1)[0]
    )
    
    # Map to colormap indices
    plot_indexed = np.full_like(pred_display, np.nan, dtype=float)
    for i, lcz_val in enumerate(ticks):
        plot_indexed[pred_display == lcz_val] = i
    plot_indexed[pred_display == 0] = np.nan  # nodata → transparent
    
    plt.figure(figsize=(12, 12))
    im = plt.imshow(plot_indexed, cmap=cmap, interpolation='none',
                    vmin=0, vmax=len(ticks) - 1)
    
    # Colorbar with class names
    cbar = plt.colorbar(im, fraction=0.03, pad=0.04)
    cbar.set_ticks(range(len(ticks)))
    cbar.set_ticklabels([f"LCZ {v} — {l}" for v, l in zip(ticks, labels_list)], fontsize=9)
    
    plt.title('LCZ Prediction — TESSERA 2024', fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'{BASE_DIR}/outputs_publications/models_alphaEarth/prediction_LCZ_alphaEarth_200Epochs.png',
                dpi=300, bbox_inches='tight', transparent=True)
    plt.close()
    print("✅ Detailed prediction with legend saved")

import csv

# ── Save per-class IoU to CSV ─────────────────────────────
csv_file = f'{BASE_DIR}/outputs_publications/models_alphaEarth/per_class_iou.csv'

with open(csv_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Index', 'LCZ Value', 'Class Name', 'IoU'])  # header

    for idx, class_iou in enumerate(per_class_ious):
        lcz_val = reverse_mapping[idx]
        class_name = LCZ_NAMES.get(lcz_val, 'Unknown')
        writer.writerow([idx, lcz_val, class_name, f"{class_iou:.4f}"])
        print(f"LCZ {lcz_val:2d} ({class_name:<22s}): IoU={class_iou:.4f}")

print(f"\n✅ Per-class IoU saved to '{csv_file}'")

# ── Final Summary ─────────────────────────────────────────────
print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"\nFinal Results:")
print(f"  • Mean IoU:         {mean_iou:.4f}")
print(f"  • Data type:        AlphaEarth Embeddings (64 channels)")
print(f"  • Normalization:    None (values preserved)")
print(f"  • Training samples: {len(X_train)}")
print(f"  • Test samples:     {len(X_test)}")
print(f"  • Classes detected: {N_CLASSES}")
print(f"\nOutput files saved to:")
print(f"  • Models:       outputs_publications/models_alphaEarth/")
print(f"  • Predictions:  outputs_publications/models_alphaEarth/")
print(f"  • Test dataset: outputs_publications/models_alphaEarth/")
print("="*60)

