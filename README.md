# Dice-Detection-Yolov8

## Project Overview
This project focuses on detecting and recognizing dice values using an Intel RealSense D435i camera and the YOLO object detection framework. The system captures images of dice, classifies the visible face value, and serves as a foundation for future integration with a UR robot for automated inspection and handling tasks.
The goal is to recognize dice numbers (1–6) from camera images and eventually integrate the detection system with a robotic setup

### Objectives
The objectives of this project are:

Detect dice using computer vision and Roboflow

Recognize dice face values (1-6)

Train a YOLO model using a custom dataset

Use Intel RealSense camera for image acquisition

Prepare for future robot integration

## Hardware
The following hardware was used:

-Intel RealSense D435i Camera

-Computer running Windows

-Custom dice dataset

-UR Robot (future integration)

## Software
The following software tools were used:

-Python

-OpenCV

-Roboflow

-Ultralytics YOLOv8

-Visual Studio Code

## Dataset Collection
Images were collected using the Intel RealSense D435i camera positioned above the workspace.The dataset was prepared and annotated using Roboflow.

Dataset statistics:

Total Images: 518
Dice Classes:
-dice_1
-dice_2
-dice_3
-dice_4
-dice_5
-dice_6

## Training images - 363
## Validation images - 103
## Testing images - 52
## Total images : 518

Different orientations and positions of the dice were captured to improve model robustness.
The dataset was checked using a Python script to verify class distribution, annotation counts, and missing labels.

All existing annotations passed the structural checks.


## Model Training

A YOLOv8 Nano model was trained for 50 epochs using the existing dataset.

The retrained model was saved separately to preserve the previous model and original dataset.

Training configuration:

Model: YOLOv8n

Epochs: 50

Image size: 640 × 640

Framework: Ultralytics

Training device: CPU

## Training Workflow
-RealSense Camera

        ↓
        
-Image Collection

        ↓
        
-Annotation (Roboflow)

        ↓
        
-Dataset Export

        ↓
        
-YOLOv8 Training

        ↓
        
-Model Testing

        ↓
        
-Real-Time Detection


## Technologies Used
Python 3.12

Ultralytics YOLOv8

OpenCV

Intel RealSense D435i

Roboflow

Visual Studio Code


## Model Validation Results

The retrained model was evaluated using 103 validation images.

Precision result - 99.6%

Recall result -	100%

mAP@50 result - 100%

mAP@50:95 result - 82.7%

The results show strong dice detection performance on the existing validation dataset.

However, further evaluation is required to assess performance on unseen images and different viewing angles.


## Camera Testing

The initial model was tested using an Intel RealSense D435i camera.

Images were captured from different viewing angles, and the model successfully generated dice number predictions.

Further testing is needed to verify prediction accuracy under different orientations and lighting conditions.


## Project Status
### Completed:

 -RealSense camera setup
 
- Image collection
- 
 -Image annotation
  
- Dataset export
- 
- Trained and retrained the YOLOv8 model
- 
- Model validation completed
  

## I've made good progress with the dice detection project. The model can recognize dice numbers, and I've added an initial angle estimation feature using OpenCV.

## I've tested the program on 363 images and saved the results. The current angle represents the dice's rotation in the image, so I'm now working on improving it to meet the camera viewing-angle requirement."

<img width="883" height="302" alt="image" src="https://github.com/user-attachments/assets/7cd4cbf9-0ce9-444f-9a70-9f82dafa2afb" />


<img width="845" height="391" alt="image" src="https://github.com/user-attachments/assets/c10f77c6-96ee-428d-87c8-1531da369fb5" />

<img width="528" height="389" alt="image" src="https://github.com/user-attachments/assets/0073a9da-a786-4a87-a982-96d702c1161c" />


### Example Inference Result

The YOLOv8 model was tested on an existing dice image.

**Prediction:**
- Detected class: dice_2
- Confidence: 88%

![YOLOv8 Dice Detection Result](dice_prediction_example.jpg)

### Running Inference

Place your image in the project folder and name it
`test_image.jpg`, or use the actual path to your image.

## Run:

```cmd
python inference.py --model models/best.pt --source test_image.jpg



## Angle Estimation

An experimental OpenCV-based method was implemented to estimate 2D dice rotation using:

Canny edge detection
Contour detection
Minimum-area rectangle analysis

However, this method does not calculate the actual camera viewing angle.

## Current Limitations
The dataset does not yet meet the required minimum of 80 training and 20 validation images per dice number.
Some 2D rotation estimates are unreliable.
Numerical camera viewing-angle estimation has not been validated.

### Future Work:

 -UR robot integration.
- Clarify and implement angle recognition
 -Real-time robotic decision making


