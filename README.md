# Smart Cashier

Barcode-free self-checkout using a webcam, YOLOv8 object detection and MediaPipe hand gestures.

## Features
- Real-time product detection with YOLOv8n, pretrained on COCO
- Hand gestures: Thumbs up = add item, Thumbs down = remove last item, Peace sign = pay
- Temporal smoothing using the median of the last 10 frames
- Receipts saved as text and screenshot in the receipts folder
- Keyboard fallback: A add, U undo, Enter pay, R reset, Q quit

## Tech Stack
Python, OpenCV, Ultralytics YOLOv8, MediaPipe Gesture Recognizer, NumPy

## Installation
    pip install -r requirements.txt

## Run
    python smart_cashier.py

The models download automatically on first run.

## Limitations
- Only recognizes COCO classes such as bottle, cell phone, orange, laptop and book
- Does not distinguish brands
- Lower accuracy in poor lighting or busy backgrounds

## Future Work
- Custom training on real branded products
- Inventory database and sales dashboard
- PDF receipts and QR payment
