
from pathlib import Path
from ultralytics import YOLO
import ultralytics
import sys

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(r"C:\Users\h27840\Desktop")

MODEL_PATH = BASE_DIR / "yolov8n.pt"

TRAIN_IMAGES = BASE_DIR / "train" / "images"
VALID_IMAGES = BASE_DIR / "valid" / "images"
TEST_IMAGES = BASE_DIR / "test" / "images"

TRAIN_LABELS = BASE_DIR / "train" / "labels"
VALID_LABELS = BASE_DIR / "valid" / "labels"
TEST_LABELS = BASE_DIR / "test" / "labels"

DATA_YAML = BASE_DIR / "dice_training_data.yaml"

OUTPUT_DIR = BASE_DIR / "runs" / "detect"

EXPERIMENT_NAME = "dice_retrain_50"

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

print("=" * 55)
print("ROBOAI - YOLOv8 DICE DETECTION")
print("=" * 55)

print("Python:", sys.version)
print("Ultralytics:", ultralytics.__version__)

required_paths = [
    MODEL_PATH,
    TRAIN_IMAGES,
    VALID_IMAGES,
    TEST_IMAGES,
    TRAIN_LABELS,
    VALID_LABELS,
    TEST_LABELS
]

for path in required_paths:
    if not path.exists():
        raise FileNotFoundError(f"Missing path: {path}")

    print("FOUND:", path)

# ==========================================
# 3. COUNT DATASET IMAGES
# ==========================================

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def count_images(folder):
    return sum(
        1 for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )

train_count = count_images(TRAIN_IMAGES)
valid_count = count_images(VALID_IMAGES)
test_count = count_images(TEST_IMAGES)

print("\nDATASET INFORMATION")
print("Training images:", train_count)
print("Validation images:", valid_count)
print("Test images:", test_count)

if train_count < 480 or valid_count < 120:
    print("\nWARNING: Dataset does not yet meet teacher requirements.")
    print("This is a preliminary training experiment.")

# ==========================================
# 4. CREATE NEW DATA YAML
# ==========================================

yaml_content = f"""
path: {BASE_DIR.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 6
names:
  0: dice_1
  1: dice_2
  2: dice_3
  3: dice_4
  4: dice_5
  5: dice_6
"""

DATA_YAML.write_text(
    yaml_content.strip() + "\n",
    encoding="utf-8"
)

print("\nNew YAML created:", DATA_YAML)

# ==========================================
# 5. LOAD YOLOv8n MODEL
# ==========================================

print("\nLoading YOLOv8n model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")

# ==========================================
# 6. START TRAINING
# ==========================================

print("\nStarting YOLO training...")

results = model.train(
    data=str(DATA_YAML),
    epochs=50,
    imgsz=640,
    batch=8,
    workers=0,
    seed=42,
    deterministic=True,
    project=str(OUTPUT_DIR),
    name=EXPERIMENT_NAME,
    exist_ok=False,
    save=True,
    plots=True,
    verbose=True,
    patience=50
)

# ==========================================
# 7. FIND NEW TRAINED MODEL
# ==========================================

training_folder = Path(results.save_dir)

new_best_model = training_folder / "weights" / "best.pt"
new_last_model = training_folder / "weights" / "last.pt"

print("\nTRAINING COMPLETED!")

if new_best_model.exists():
    print("\nSUCCESS! New best model saved:")
    print(new_best_model)

    size_mb = new_best_model.stat().st_size / (1024 * 1024)
    print("Model size:", round(size_mb, 2), "MB")
else:
    print("\nERROR: best.pt was not found.")

if new_last_model.exists():
    print("\nLast model:")
    print(new_last_model)

# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("TRAINING SUMMARY")
print("=" * 55)

print("Base model: yolov8n.pt")
print("Epochs: 50")
print("Training images:", train_count)
print("Validation images:", valid_count)
print("Test images:", test_count)
print("New model:", new_best_model)

print("\nPrevious best.pt remains untouched.")
print("Original data.yaml remains untouched.")
print("Original images remain untouched.")

print("\nROBOAI TRAINING SCRIPT FINISHED!")
print("=" * 55)
