# 🚦 Smart Traffic System

AI-powered traffic monitoring with vehicle detection, speed estimation, helmet detection, and violation monitoring.

## 📁 Structure

```
Smart_Traffic_System/
├── config/              # Dataset configs
├── models/              # Model weights (.pt)
├── data/                # Training data (put here)
└── src/
    ├── vehicle_detection/
    │   ├── train_model.py       # 🏋️ Train
    │   ├── validate_model.py    # 🏋️ Validate
    │   ├── predict_image.py     # 🔮 Image inference
    │   ├── predict_video.py     # 🔮 Video inference
    │   ├── helmet_detection.py  # 🔮 Helmet check
    │   └── count_video.py       # 🔮 Count vehicles
    ├── speed_detection/
    │   └── vehicle_tracker.py   # 🔮 Speed estimation
    └── violation_detection/
        └── traffic_monitor.py   # 🔮 Violation detection
```

## 📂 Data (For Training)

```
data/your_dataset/
├── train/
│   ├── images/    # .jpg/.png
│   └── labels/    # .txt (YOLO format)
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## 🚀 Usage

**Training:**
```bash
cd src/vehicle_detection
python train_model.py --data ../../config/combined_dataset.yaml --epochs 100
python validate_model.py --weights runs/train/exp/weights/best.pt --data ../../config/combined_dataset.yaml
```

**Inference:**
```bash
# Image detection
python predict_image.py --source test.jpg --weights ../../models/yolov11n.pt

# Video detection
python predict_video.py --source video.mp4 --weights ../../models/yolov11n.pt

# Webcam
python predict_video.py --source 0

# Helmet detection
python helmet_detection.py --mode video --source video.mp4

# Vehicle counting
python count_video.py

# Speed estimation
cd ../speed_detection
python vehicle_tracker.py

# Violation monitoring
cd ../violation_detection
python traffic_monitor.py
```

## 🤖 Models

| Model | Size | FPS |
|-------|------|-----|
| YOLOv10n | 6MB | 45 |
| YOLOv11n | 8MB | 35 |
| YOLOv12s | 25MB | 25 |


## 📄 License

MIT License

---

⭐ Star if helpful • Made with ❤️ for traffic safety
