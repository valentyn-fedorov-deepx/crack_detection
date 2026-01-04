import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO

PROJECT_NAME = "crack_seg_rnd_v1"
# Using the largest model for maximum accuracy on cracks
MODEL_TYPE = "yolov8x-seg.pt" 
DATA_YAML = "datasets/crack_seg/data.yaml"
VIDEO_SOURCE = "input_video/test.mp4"

# Hyperparameters
IMG_SIZE = 640        # Increase to 1024 or 1280 if cracks are very thin and images are 4K
EPOCHS = 100          # Higher epoch count for convergence
BATCH_SIZE = 24       # Adjusted for 4090 VRAM (24GB). Reduce if OOM occurs.
WORKERS = 8           # Data loader workers
PATIENCE = 15         # Early stopping

def train_pipeline():
    """
    Step 1: Train the model using Transfer Learning.
    Optimized for single-GPU high-end hardware.
    """
    print(f"\n[INFO] Initializing {MODEL_TYPE} on GPU...")
    model = YOLO(MODEL_TYPE)

    print(f"[INFO] Starting training for {EPOCHS} epochs...")
    model.train(
        data=DATA_YAML,
        project="runs/train",
        name=PROJECT_NAME,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=0,           # RTX 4090
        workers=WORKERS,
        patience=PATIENCE,
        save=True,          # Save checkpoints
        plots=True,         # Auto-generate training plots
        exist_ok=True,      # Overwrite existing project folder if exists
        amp=True,           # Automatic Mixed Precision (faster)
        verbose=False       # Reduce log clutter
    )
    
    print(f"[INFO] Training completed. Artifacts saved to runs/train/{PROJECT_NAME}")
    return model

def validate_pipeline(model_path):
    """
    Step 2: Validate model performance on unseen data.
    """
    print(f"\n[INFO] Validating model: {model_path}")
    model = YOLO(model_path)
    
    metrics = model.val(
        data=DATA_YAML, 
        split='val', 
        device=0, 
        plots=True
    )
    
    # Extract key segmentation metrics
    mask_map50 = metrics.seg.map50
    mask_map = metrics.seg.map    # mAP50-95
    
    print(f"\n--- Validation Results ---")
    print(f"mAP@50 (Mask):    {mask_map50:.4f}")
    print(f"mAP@50-95 (Mask): {mask_map:.4f}")
    
    return metrics

def plot_custom_metrics(run_path):
    """
    Step 3: Generate clean, publication-ready training curves.
    """
    csv_path = os.path.join(run_path, "results.csv")
    if not os.path.exists(csv_path):
        print("[WARN] No results.csv found. Skipping plotting.")
        return

    # Clean column names
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    plt.figure(figsize=(14, 6))
    sns.set_theme(style="whitegrid")

    # Subplot 1: Segmentation Loss
    plt.subplot(1, 2, 1)
    sns.lineplot(data=df, x='epoch', y='train/seg_loss', label='Train Loss')
    sns.lineplot(data=df, x='epoch', y='val/seg_loss', label='Val Loss')
    plt.title('Segmentation Loss Convergence')
    plt.ylabel('Loss')

    # Subplot 2: mAP Metrics
    plt.subplot(1, 2, 2)
    sns.lineplot(data=df, x='epoch', y='metrics/mAP50(M)', label='mAP@50 Mask')
    sns.lineplot(data=df, x='epoch', y='metrics/mAP50-95(M)', label='mAP@50-95 Mask')
    plt.title('Mean Average Precision (Segmentation)')
    plt.ylabel('mAP')

    out_file = os.path.join(run_path, "rnd_metrics_summary.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"[INFO] Custom plots saved: {out_file}")

def video_inference(model_path):
    """
    Step 4: Run inference on video and save the result with overlays.
    """
    if not os.path.exists(VIDEO_SOURCE):
        print(f"[ERROR] Video source not found: {VIDEO_SOURCE}")
        return

    print(f"\n[INFO] Processing video: {VIDEO_SOURCE}...")
    model = YOLO(model_path)
    
    model.predict(
        source=VIDEO_SOURCE,
        save=True,
        imgsz=IMG_SIZE,
        conf=0.4,           # Confidence threshold (adjust based on noise)
        iou=0.5,            # NMS IoU threshold
        project="runs/detect",
        name="video_inference",
        exist_ok=True,
        device=0,
        verbose=False
    )
    print(f"[INFO] Inference done. Check: runs/detect/video_inference/")

if __name__ == "__main__":
    try:
        # 1. Train
        train_pipeline()
        
        # Path to best weights
        best_weights = f"runs/train/{PROJECT_NAME}/weights/best.pt"
        
        # 2. Validate
        validate_pipeline(best_weights)
        
        # 3. Visualize
        plot_custom_metrics(f"runs/train/{PROJECT_NAME}")
        
        # 4. Inference
        video_inference(best_weights)
        
    except Exception as e:
        print(f"\n[CRITICAL ERROR] {e}")