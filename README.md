# Family Face Recognition

A real-time face recognition web app that identifies family members via webcam and displays their stored details.

## How it works

1. A custom YOLOv8 model was trained on annotated photos of 4 family members (Roboflow for annotation, Google Colab for training).
2. The FastAPI backend loads this trained model (`face_best.pt`).
3. The frontend accesses the user's webcam via the browser and lets them capture a frame.
4. That frame is sent to the `/recognize` endpoint, where YOLO detects and classifies the face.
5. The matched class is mapped to stored details (name, age, occupation, height) and returned to the frontend.
6. Details are displayed instantly on the page.

## Tech Stack

- YOLOv8 (Ultralytics) — face detection + classification
- FastAPI — backend framework
- HTML, CSS, JavaScript — frontend, webcam access via `getUserMedia()`
- Roboflow — dataset annotation
- Google Colab — model training

## Setup

1. Create and activate a virtual environment: