import os
from ultralytics import YOLO

MODEL_PATH = "runs/train/crack_seg_rnd_v1/weights/best.pt" 
VIDEO_PATH = "input_video/test.mp4"
OUTPUT_DIR = "runs/detect/manual_test"

def run_manual_test():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Не знайдено файл ваг: {MODEL_PATH}")
        print("Ви впевнені, що тренування завершилось успішно?")
        return

    print(f"[INFO] Завантаження ваг з: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"[INFO] Обробка відео: {VIDEO_PATH}...")
    results = model.predict(
        source=VIDEO_PATH,
        save=True,          
        project=OUTPUT_DIR, 
        name="result",      
        imgsz=640,          
        conf=0.4,           
        device=0,           
        stream=False,       
        show=True           
    )

    print(f"[INFO] Готово! Результат тут: {OUTPUT_DIR}/result/")

if __name__ == "__main__":
    run_manual_test()