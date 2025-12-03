#!/usr/bin/env python3
"""Validate YOLO model performance."""

from ultralytics import YOLO
import torch
import argparse
import os

def validate_model(weights, data_yaml, device=None, split='val'):
    """
    Validate YOLO model.
    
    Args:
        weights: Path to model weights (.pt file)
        data_yaml: Path to dataset YAML config
        device: GPU device (0, 1, etc. or 'cpu')
        split: Dataset split to validate on ('val' or 'test')
    """
    # Check GPU
    if device is None:
        device = 0 if torch.cuda.is_available() else 'cpu'
    
    if device != 'cpu' and not torch.cuda.is_available():
        print("⚠️  GPU not available. Using CPU instead.")
        device = 'cpu'
    
    print(f"\n{'='*60}")
    print(f"📊 Starting Validation")
    print(f"{'='*60}")
    print(f"Model: {weights}")
    print(f"Data: {data_yaml}")
    print(f"Split: {split}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    # Load model
    model = YOLO(weights)
    
    # Validate
    metrics = model.val(
        data=data_yaml,
        split=split,
        device=device,
        verbose=True
    )
    
    # Print results
    print(f"\n{'='*60}")
    print(f"✅ Validation Results")
    print(f"{'='*60}")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    print(f"{'='*60}\n")
    
    return metrics

def main():
    parser = argparse.ArgumentParser(description='Validate YOLO model')
    parser.add_argument('--weights', type=str, required=True,
                        help='Path to model weights')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to dataset YAML file')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (0, 1, cpu)')
    parser.add_argument('--split', type=str, default='val',
                        choices=['val', 'test'],
                        help='Dataset split to validate on')
    
    args = parser.parse_args()
    
    # Validate files exist
    if not os.path.exists(args.weights):
        print(f"❌ Error: Model weights not found: {args.weights}")
        return
    
    if not os.path.exists(args.data):
        print(f"❌ Error: Data file not found: {args.data}")
        return
    
    validate_model(
        weights=args.weights,
        data_yaml=args.data,
        device=args.device,
        split=args.split
    )

if __name__ == "__main__":
    main()
