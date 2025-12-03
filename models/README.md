# Models Directory

Đặt các file model weights (.pt) vào đây.

## Required Models

### 1. Vehicle Detection Models (choose one):
- **yolov10n.pt** (6MB, 45 FPS) - Fastest
- **yolov11n.pt** (8MB, 35 FPS) - Recommended ⭐
- **yolov12s.pt** (25MB, 25 FPS) - Most accurate

Download: https://github.com/ultralytics/ultralytics

### 2. Helmet Detection Model:
- **helmet_best.pt** - Custom trained model for helmet detection

### 3. License Plate Model (optional):
- **license_plate_best.pt** - For license plate recognition

## Model Structure

```
models/
├── yolov11n.pt           # Vehicle detection
├── helmet_best.pt        # Helmet detection  
└── license_plate_best.pt # License plate (optional)
```

## Usage in Code

All scripts use relative paths:
```python
# Vehicle detection
model = YOLO("../../models/yolov11n.pt")

# Helmet detection  
detector = HelmetDetector(model_path="../../models/helmet_best.pt")
```

## Training Your Own Models

After training, copy the best weights here:
```bash
# Copy from training output
cp runs/train/exp/weights/best.pt models/your_model_name.pt
```

Then use in your scripts:
```bash
python predict_image.py --weights ../../models/your_model_name.pt --source test.jpg
```
