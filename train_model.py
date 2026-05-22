import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from keras.src.legacy.preprocessing.image import ImageDataGenerator

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.utils.class_weight import compute_class_weight

# =========================
# FIX RANDOMNESS
# =========================

tf.random.set_seed(42)
np.random.seed(42)
random.seed(42)

# =========================
# SETTINGS
# =========================

IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
DATASET_PATH = "processed_dataset"

# =========================
# IMAGE GENERATORS
# =========================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# =========================
# LOAD DATA
# =========================

train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

# =========================
# PRINT CLASS DISTRIBUTION
# =========================

print("\n" + "="*50)
print("CLASS DISTRIBUTION")
print("="*50)

class_counts = np.bincount(train_data.classes)
print(f"\nTraining Data:")
print(f"  Not Bored (Class 0): {class_counts[0]} samples")
print(f"  Bored (Class 1): {class_counts[1]} samples")
print(f"  Ratio: {class_counts[0]/class_counts[1]:.2f}:1")

val_class_counts = np.bincount(val_data.classes)
print(f"\nValidation Data:")
print(f"  Not Bored (Class 0): {val_class_counts[0]} samples")
print(f"  Bored (Class 1): {val_class_counts[1]} samples")

# =========================
# COMPUTE CLASS WEIGHTS
# =========================

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)
class_weights = dict(enumerate(class_weights))

print("\n" + "="*50)
print("CLASS WEIGHTS")
print("="*50)
print(f"Not Bored (Class 0): {class_weights[0]:.4f}")
print(f"Bored (Class 1): {class_weights[1]:.4f}")

# =========================
# LOAD PRETRAINED MODEL
# FIX: Unfreeze last 50 layers instead of 30 so the model
#      can adapt more of MobileNetV2 to this specific task.
# =========================

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = True
for layer in base_model.layers[:-50]:   # FIX: was [:-30]
    layer.trainable = False

print(f"\nTrainable layers: {sum(1 for l in base_model.layers if l.trainable)} / {len(base_model.layers)}")

# =========================
# BUILD MODEL
# FIX: Added BatchNormalization and a second Dense layer
#      for more capacity. Increased Dropout to reduce
#      overfitting from the larger head.
# =========================

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),          # FIX: stabilises activations
    layers.Dense(256, activation='relu'), # FIX: more capacity (was 128)
    layers.Dropout(0.4),                  # FIX: higher dropout (was 0.3)
    layers.Dense(64, activation='relu'),  # FIX: added second dense layer
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

# =========================
# COMPILE MODEL
# FIX: Lower learning rate for fine-tuning a pretrained model.
#      Added AUC as a tracked metric so callbacks can monitor it.
# =========================

model.compile(
    optimizer=Adam(learning_rate=0.00005),  # FIX: was 0.0001
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc')   # FIX: track AUC during training
    ]
)

model.summary()

# =========================
# CALLBACKS
# FIX: Monitor val_auc instead of val_loss — a model that
#      predicts everything as one class can have low loss
#      but AUC of ~0.5, so AUC is the correct signal here.
#      Increased patience and epochs to allow longer training.
# =========================

early_stop = EarlyStopping(
    monitor='val_auc',          # FIX: was val_loss
    patience=5,                 # FIX: was 3
    restore_best_weights=True,
    mode='max'                  # FIX: higher AUC = better
)

checkpoint = ModelCheckpoint(
    "best_boredom_detector.h5",
    monitor='val_auc',          # FIX: was val_loss
    save_best_only=True,
    mode='max'                  # FIX: was min
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_auc',          # FIX: was val_loss
    factor=0.5,
    patience=3,                 # FIX: was 2
    min_lr=1e-7,
    mode='max',                 # FIX: was default (min)
    verbose=1
)

# =========================
# TRAIN MODEL
# FIX: Increased max epochs from 5 to 30. EarlyStopping
#      will halt training when val_auc stops improving,
#      so there is no risk of over-training.
# =========================

print("\n" + "="*50)
print("TRAINING MODEL")
print("="*50)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=30,                  # FIX: was 5
    callbacks=[early_stop, checkpoint, reduce_lr],
    class_weight=class_weights
)

# =========================
# SAVE FINAL MODEL
# =========================

model.save("boredom_detector.h5")
print("\nModel saved successfully!")

# =========================
# EVALUATION — THRESHOLD SEARCH
# FIX: Use macro F1 so both classes influence the optimal
#      threshold equally. Previously f1_score defaulted to
#      binary (bored class only), which caused the model to
#      predict "bored" for almost every frame.
# =========================

print("\n" + "="*50)
print("GENERATING PREDICTIONS")
print("="*50)

predictions = model.predict(val_data).flatten()
y_true      = val_data.classes

fpr, tpr, thresholds = roc_curve(y_true, predictions)
roc_auc = auc(fpr, tpr)

print(f"\nROC-AUC Score: {roc_auc:.4f}")

print("\n" + "="*50)
print("FINDING OPTIMAL THRESHOLD (macro F1)")
print("="*50)

best_f1        = 0
best_threshold = 0.5

for threshold in np.arange(0.1, 0.9, 0.01):   # FIX: finer step (was 0.05)
    y_pred_temp = (predictions > threshold).astype(int)
    f1_temp     = f1_score(
        y_true, y_pred_temp,
        average='macro',    # FIX: was default 'binary' — now balances both classes
        zero_division=0
    )
    if f1_temp > best_f1:
        best_f1        = f1_temp
        best_threshold = threshold

print(f"\nOptimal Threshold : {best_threshold:.2f}")
print(f"Macro F1 at threshold: {best_f1:.4f}")

y_pred = (predictions > best_threshold).astype(int)

# =========================
# METRICS
# =========================

accuracy  = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall    = recall_score(y_true, y_pred, zero_division=0)
f1        = f1_score(y_true, y_pred, zero_division=0)

print("\n" + "="*50)
print("MODEL EVALUATION (at optimal threshold)")
print("="*50)
print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}  (of predicted bored, how many are correct)")
print(f"Recall    : {recall:.4f}    (of actual bored, how many did we catch)")
print(f"F1 Score  : {f1:.4f}    (bored class F1)")

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_true, y_pred)

print("\n" + "="*50)
print("CONFUSION MATRIX")
print("="*50)
print("\n              Predicted")
print("            Not Bored  Bored")
print(f"Actual Not  {cm[0,0]:6d}     {cm[0,1]:6d}")
print(f"       Bored {cm[1,0]:6d}     {cm[1,1]:6d}")

# =========================
# CLASSIFICATION REPORT
# =========================

print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50 + "\n")
print(classification_report(
    y_true, y_pred,
    target_names=['Not Bored', 'Bored'],
    zero_division=0
))

print("\nClass Labels Mapping:")
print(train_data.class_indices)

print("\n" + "="*50)
print("EVALUATION COMPLETE!")
print("="*50)