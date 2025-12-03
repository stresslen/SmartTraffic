#!/usr/bin/env python3
"""Train YOLO models for vehicle detection."""

from ultralytics import YOLO
import torch
import argparse
import os

def train_model(
    data_yaml,
    model_name="yolov11n.pt",
    epochs=100,
    imgsz=640,
    batch=16,
    device=None,
    project="runs/train",
    name="exp"
):
    """
    Train YOLO model.
    
    Args:
        data_yaml: Path to dataset YAML config
        model_name: Base model (yolov10n.pt, yolov11n.pt, yolov12s.pt)
        epochs: Number of training epochs (default: 100)
        imgsz: Image size for training (default: 640)
        batch: Batch size (default: 16, reduce if GPU memory error)
        device: GPU device (0, 1, etc. or 'cpu')
        project: Project directory
        name: Experiment name
    """
    # Check GPU
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    
    if device != 'cpu' and not torch.cuda.is_available():
        print("⚠️  GPU not available. Using CPU instead.")
        device = 'cpu'
    
    print(f"\n{'='*60}")
    print(f"🏋️  Starting Training")
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    print(f"Data: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch}")
    print(f"Image size: {imgsz}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    # Load model
    model = YOLO(model_name)
    
    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=4,
        project=project,
        name=name,
        exist_ok=True,
        patience=50,          # Early stopping patience
        save_period=10,       # Save checkpoint every 10 epochs
        val=True,
        plots=True,           # Generate training plots
        cache=False,          # Don't cache images (use if low memory)
        verbose=True
    )
    
    print(f"\n{'='*60}")
    print(f"✅ Training completed!")
    print(f"Best model: {project}/{name}/weights/best.pt")
    print(f"Last model: {project}/{name}/weights/last.pt")
    print(f"{'='*60}\n")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Train YOLO model')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to dataset YAML file')
    parser.add_argument('--model', type=str, default='yolov11n.pt',
                        help='Model to use (yolov10n.pt, yolov11n.pt, yolov12s.pt)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (0, 1, cpu)')
    parser.add_argument('--project', type=str, default='runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='exp',
                        help='Experiment name')
    
    args = parser.parse_args()
    
    # Validate data file exists
    if not os.path.exists(args.data):
        print(f"❌ Error: Data file not found: {args.data}")
        print(f"   Please check the path or create the config file.")
        return
    
    train_model(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name
    )

if __name__ == "__main__":
    main()
