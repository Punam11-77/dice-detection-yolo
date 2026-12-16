
from pathlib import Path
from collections import Counter

# ============================================================
# YOLO DICE DATASET INSPECTION
# Python 3.12 compatible
#
# This script ONLY reads your dataset.
# It does NOT modify, delete, or move any files.
# ============================================================

# Main dataset directory
DATASET_DIR = Path(r"C:\Users\h27840\Desktop")

# Dataset splits
SPLITS = ["train", "valid", "test"]

# Dice classes
CLASS_NAMES = {
    0: "dice_1",
    1: "dice_2",
    2: "dice_3",
    3: "dice_4",
    4: "dice_5",
    5: "dice_6"
}

# Teacher's requirements
REQUIRED_TRAIN_IMAGES = 80
REQUIRED_VALID_IMAGES = 20

# Supported image extensions
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


def find_images(image_dir):
    """Find all supported images in a directory."""

    if not image_dir.exists():
        return []

    return sorted(
        file for file in image_dir.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_split(split_name):
    """Inspect one dataset split."""

    print("\n" + "=" * 65)
    print(f"DATASET SPLIT: {split_name.upper()}")
    print("=" * 65)

    image_dir = DATASET_DIR / split_name / "images"
    label_dir = DATASET_DIR / split_name / "labels"

    if not image_dir.exists():
        print(f"ERROR: Image folder not found: {image_dir}")
        return None

    if not label_dir.exists():
        print(f"ERROR: Label folder not found: {label_dir}")
        return None

    images = find_images(image_dir)

    print(f"Image folder: {image_dir}")
    print(f"Label folder: {label_dir}")
    print(f"Total images: {len(images)}")

    # Number of distinct images containing each class
    images_per_class = {
        class_id: set()
        for class_id in CLASS_NAMES
    }

    # Total annotations for each class
    annotations_per_class = Counter()

    missing_labels = []
    empty_labels = []
    invalid_labels = []

    for image_path in images:

        # Find corresponding YOLO annotation
        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            missing_labels.append(image_path.name)
            continue

        try:
            content = label_path.read_text(
                encoding="utf-8-sig"
            ).strip()

        except Exception as error:
            invalid_labels.append(
                (image_path.name, str(error))
            )
            continue

        if not content:
            empty_labels.append(image_path.name)
            continue

        for line_number, line in enumerate(
            content.splitlines(), start=1
        ):

            parts = line.split()

            if len(parts) != 5:
                invalid_labels.append(
                    (
                        image_path.name,
                        f"Line {line_number}: expected 5 values"
                    )
                )
                continue

            try:
                class_id = int(parts[0])

                # Check that all bounding-box values are numeric
                coordinates = [float(value) for value in parts[1:]]

                if not all(
                    0.0 <= value <= 1.0
                    for value in coordinates
                ):
                    invalid_labels.append(
                        (
                            image_path.name,
                            f"Line {line_number}: coordinates outside 0-1"
                        )
                    )
                    continue

                if class_id not in CLASS_NAMES:
                    invalid_labels.append(
                        (
                            image_path.name,
                            f"Line {line_number}: unknown class {class_id}"
                        )
                    )
                    continue

                # Count annotation
                annotations_per_class[class_id] += 1

                # Store image only once per class
                images_per_class[class_id].add(image_path.name)

            except ValueError:
                invalid_labels.append(
                    (
                        image_path.name,
                        f"Line {line_number}: invalid numeric value"
                    )
                )

    # Print class statistics
    print("\nCLASS STATISTICS")
    print("-" * 65)

    print(
        f"{'Class':<15}"
        f"{'Images':<12}"
        f"{'Annotations':<15}"
        f"{'Required':<12}"
    )

    for class_id, class_name in CLASS_NAMES.items():

        image_count = len(images_per_class[class_id])
        annotation_count = annotations_per_class[class_id]

        if split_name == "train":
            required = REQUIRED_TRAIN_IMAGES
        elif split_name == "valid":
            required = REQUIRED_VALID_IMAGES
        else:
            required = "-"

        print(
            f"{class_name:<15}"
            f"{image_count:<12}"
            f"{annotation_count:<15}"
            f"{str(required):<12}"
        )

        if split_name == "train":
            missing = max(0, REQUIRED_TRAIN_IMAGES - image_count)
            print(f"    Additional training images needed: {missing}")

        elif split_name == "valid":
            missing = max(0, REQUIRED_VALID_IMAGES - image_count)
            print(f"    Additional validation images needed: {missing}")

    # Dataset annotation problems
    print("\nANNOTATION FILE CHECK")
    print("-" * 65)

    print(f"Images without label files: {len(missing_labels)}")
    print(f"Empty label files: {len(empty_labels)}")
    print(f"Invalid annotation entries: {len(invalid_labels)}")

    if missing_labels:
        print("\nImages with missing labels:")
        for name in missing_labels[:20]:
            print(f"  - {name}")

    if empty_labels:
        print("\nImages with empty labels:")
        for name in empty_labels[:20]:
            print(f"  - {name}")

    if invalid_labels:
        print("\nInvalid annotation examples:")
        for name, reason in invalid_labels[:20]:
            print(f"  - {name}: {reason}")

    return {
        "total_images": len(images),
        "images_per_class": images_per_class,
        "annotations_per_class": annotations_per_class,
        "missing_labels": len(missing_labels),
        "empty_labels": len(empty_labels),
        "invalid_labels": len(invalid_labels)
    }


def main():

    print("=" * 65)
    print("YOLO DICE DETECTION - DATASET INSPECTION")
    print("=" * 65)

    print(f"\nDataset location: {DATASET_DIR}")

    if not DATASET_DIR.exists():
        print("\nERROR: Dataset directory does not exist.")
        return

    results = {}

    for split in SPLITS:
        results[split] = inspect_split(split)

    # Final summary
    print("\n" + "=" * 65)
    print("FINAL DATASET SUMMARY")
    print("=" * 65)

    for split in SPLITS:

        result = results[split]

        if result is None:
            print(f"{split.upper()}: Could not inspect.")
            continue

        print(
            f"{split.upper()}: "
            f"{result['total_images']} images"
        )

    print("\nTRAINING REQUIREMENTS")
    print("-" * 65)

    train_result = results["train"]

    if train_result is not None:

        for class_id, class_name in CLASS_NAMES.items():

            current = len(
                train_result["images_per_class"][class_id]
            )

            additional = max(
                0,
                REQUIRED_TRAIN_IMAGES - current
            )

            print(
                f"{class_name}: {current}/80 images | "
                f"Need {additional} more"
            )

    print("\nVALIDATION REQUIREMENTS")
    print("-" * 65)

    valid_result = results["valid"]

    if valid_result is not None:

        for class_id, class_name in CLASS_NAMES.items():

            current = len(
                valid_result["images_per_class"][class_id]
            )

            additional = max(
                0,
                REQUIRED_VALID_IMAGES - current
            )

            print(
                f"{class_name}: {current}/20 images | "
                f"Need {additional} more"
            )

    print("\n" + "=" * 65)
    print("INSPECTION COMPLETED")
    print("No images or annotations were modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
