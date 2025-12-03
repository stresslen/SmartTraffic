#!/usr/bin/env python3
"""Run YOLO inference on videos."""

from ultralytics import YOLO
import argparse
import os
import torch

def predict_video(source, weights, conf=0.25, save=True, device=None):
    """
    Run detection on videos.
    
    Args:
        source: Path to video file or 0 for webcam
        weights: Path to model weights
        conf: Confidence threshold
        save: Save results
        device: GPU device (0, 1, etc. or 'cpu')
    """
    # Check GPU
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    
    if device != 'cpu' and not torch.cuda.is_available():
        print("⚠️  GPU not available. Using CPU instead.")
        device = 'cpu'
    
    print(f"\n{'='*60}")
    print(f"🔮 Running Video Inference")
    print(f"{'='*60}")
    print(f"Model: {weights}")
    print(f"Source: {source}")
    print(f"Confidence: {conf}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    # Load model
    model = YOLO(weights)
    
    # Predict
    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        device=device,
        project='runs/detect',
        name='exp',
        exist_ok=True,
        stream=True  # Stream for better performance on videos
    )
    
    # Process results
    for r in results:
        pass  # Results are automatically saved if save=True
    
    print(f"\n✅ Detection completed!")
    if save:
        print(f"Results saved to: runs/detect/exp")
    print()

def main():
    parser = argparse.ArgumentParser(description='YOLO video inference')
    parser.add_argument('--source', type=str, required=True,
                        help='Path to video file or 0 for webcam')
    parser.add_argument('--weights', type=str, default='../../models/yolov11n.pt',
                        help='Path to model weights')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--save', action='store_true', default=True,
                        help='Save results')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (0, 1, cpu)')
    
    args = parser.parse_args()
    
    # Validate inputs
    if args.source != '0' and not os.path.exists(args.source):
        print(f"❌ Error: Source not found: {args.source}")
        return
    
    if not os.path.exists(args.weights):
        print(f"❌ Error: Model weights not found: {args.weights}")
        return
    
    predict_video(
        source=args.source if args.source != '0' else 0,
        weights=args.weights,
        conf=args.conf,
        save=args.save,
        device=args.device
    )

if __name__ == "__main__":
    main()
