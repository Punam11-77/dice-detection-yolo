"""
YOLOv8 Dice Detection - Inference

Loads a trained YOLOv8 model, detects dice in an image,
and saves an annotated prediction image.

Classes: dice_1 to dice_6
"""

from pathlib import Path
import argparse

from ultralytics import YOLO


def main():
    # Read the input image and model paths.
    parser = argparse.ArgumentParser(
        description="Run YOLOv8 dice detection"
    )

    parser.add_argument(
        "--model",
        default="models/best.pt",
        help="Path to trained YOLO model"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Path to input image"
    )

    args = parser.parse_args()

    # Check that the required files exist.
    model_path = Path(args.model)
    image_path = Path(args.source)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    # Load the trained model.
    model = YOLO(str(model_path))

    # Run inference and save annotated results.
    results = model.predict(
        source=str(image_path),
        conf=0.25,
        imgsz=640,
        save=True,
        project="results",
        name="predictions",
        exist_ok=False
    )

    # Print detected dice numbers and confidence scores.
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            print(
                f"Detected: {result.names[class_id]}, "
                f"Confidence: {confidence:.2f}"
            )

    print("Inference completed!")
    print("Results saved to:", results[0].save_dir)


if __name__ == "__main__":
    main()