import os
import cv2
import pandas as pd
import mediapipe as mp
from tqdm import tqdm
from collections import Counter

# =========================
# PATHS
# =========================

DATASET_DIR = "dataset"

TRAIN_FOLDER = os.path.join(DATASET_DIR, "Train")
LABELS_FILE = os.path.join(DATASET_DIR, "Labels", "TrainLabels.csv")

OUTPUT_BORED = os.path.join("processed_dataset", "bored")
OUTPUT_NOT_BORED = os.path.join("processed_dataset", "not_bored")

# Create output folders
os.makedirs(OUTPUT_BORED, exist_ok=True)
os.makedirs(OUTPUT_NOT_BORED, exist_ok=True)

# =========================
# MEDIAPIPE FACE DETECTOR
# FIX: Use model_selection=1 for wider shots,
#      lower confidence threshold to detect more faces
# =========================

mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=1,              # FIX: handles faces up to 5m away (was 0)
    min_detection_confidence=0.4    # FIX: slightly lower to catch more faces (was 0.5)
)

# =========================
# LOAD CSV
# =========================

df = pd.read_csv(LABELS_FILE)

print("\n" + "="*60)
print("DATASET ANALYSIS")
print("="*60)

print(f"\nOriginal dataset size: {len(df)}")
print(f"Boredom label distribution:")
print(df['Boredom'].value_counts().sort_index())

# =========================
# SMART SAMPLING FOR BALANCE
# =========================

not_bored_df = df[df['Boredom'].isin([0, 1])]   # Not bored
bored_df     = df[df['Boredom'].isin([2, 3, 4, 5])]  # Bored

print(f"\nNot Bored samples available: {len(not_bored_df)}")
print(f"Bored samples available: {len(bored_df)}")

min_class_size = min(len(not_bored_df), len(bored_df))

not_bored_sampled = not_bored_df.sample(n=min_class_size, random_state=42)
bored_sampled     = bored_df.sample(n=min_class_size, random_state=42)

df_balanced = pd.concat([not_bored_sampled, bored_sampled]).sample(frac=1, random_state=42)

print(f"\n" + "="*60)
print("BALANCED SAMPLING STRATEGY")
print("="*60)
print(f"\nUsing {min_class_size} samples from each class")
print(f"Total clips to process: {len(df_balanced)}")

# =========================
# PROCESS VIDEOS
# =========================

saved_count      = 0
skipped_no_face  = 0          # FIX: track frames skipped due to no face
class_distribution = Counter()
failed_videos    = []

for index, row in tqdm(df_balanced.iterrows(), total=len(df_balanced), desc="Processing Videos"):

    clip_id    = str(row["ClipID"])
    clip_name  = clip_id.replace(".avi", "")
    boredom_label = row["Boredom"]

    if boredom_label in [0, 1]:
        class_name    = "not_bored"
        output_folder = OUTPUT_NOT_BORED
        class_distribution['not_bored'] += 1
    else:
        class_name    = "bored"
        output_folder = OUTPUT_BORED
        class_distribution['bored'] += 1

    parent_folder = clip_name[:6]

    video_path = os.path.join(
        TRAIN_FOLDER,
        parent_folder,
        clip_name,
        clip_id
    )

    if not os.path.exists(video_path):
        failed_videos.append(video_path)
        continue

    try:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            failed_videos.append(video_path)
            continue

        frame_count = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            if frame_count % 30 != 0:
                continue

            # Resize before detection
            frame = cv2.resize(frame, (224, 224))

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results   = face_detector.process(rgb_frame)

            # =========================
            # FIX: Skip frames with no face detected.
            # Previously saving the raw frame when no face was
            # found polluted training data with inconsistent samples.
            # =========================

            if results.detections:

                detection = results.detections[0]
                bbox      = detection.location_data.relative_bounding_box

                h, w, _ = frame.shape

                x      = max(0, int(bbox.xmin * w))
                y      = max(0, int(bbox.ymin * h))
                width  = max(1, int(bbox.width  * w))
                height = max(1, int(bbox.height * h))

                # Clamp to frame boundaries
                x      = min(x, w - 1)
                y      = min(y, h - 1)
                width  = min(width,  w - x)
                height = min(height, h - y)

                face_crop = frame[y:y + height, x:x + width]

                if face_crop.size == 0:
                    skipped_no_face += 1
                    continue

                save_frame = cv2.resize(face_crop, (224, 224))

            else:
                # FIX: Skip instead of saving the full frame
                skipped_no_face += 1
                continue

            # =========================
            # SAVE IMAGE
            # =========================

            image_name = f"{clip_name}_frame_{frame_count}.jpg"
            save_path  = os.path.join(output_folder, image_name)

            success = cv2.imwrite(save_path, save_frame)

            if success:
                saved_count += 1

        cap.release()

    except Exception as e:
        failed_videos.append(f"{video_path} (Error: {str(e)})")
        continue

# =========================
# REPORT RESULTS
# =========================

print("\n" + "="*60)
print("DATASET PREPARATION COMPLETE")
print("="*60)

bored_count     = len(os.listdir(OUTPUT_BORED))
not_bored_count = len(os.listdir(OUTPUT_NOT_BORED))

print(f"\nTotal images saved  : {saved_count}")
print(f"Frames skipped (no face detected): {skipped_no_face}")
print(f"\nClass Distribution in Output:")
print(f"  Not Bored frames : {not_bored_count}")
print(f"  Bored frames     : {bored_count}")

if bored_count > 0 and not_bored_count > 0:
    ratio = max(bored_count, not_bored_count) / min(bored_count, not_bored_count)
    print(f"  Class ratio      : {ratio:.2f}:1")
    if ratio > 1.5:
        print("  WARNING: Classes are imbalanced. Consider re-running with a larger sample.")

if failed_videos:
    print(f"\nFailed to process {len(failed_videos)} videos:")
    for failed in failed_videos[:5]:
        print(f"  - {failed}")
    if len(failed_videos) > 5:
        print(f"  ... and {len(failed_videos) - 5} more")
else:
    print("\nAll videos processed successfully!")

print("\n" + "="*60)
print("Next step: Run train_model.py to train the model")
print("="*60)