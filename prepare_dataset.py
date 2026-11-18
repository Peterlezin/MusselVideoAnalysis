
import cv2
import json
from pathlib import Path

# Каталоги проекта
BASE_DIR = Path(r"D:\MusselVideoAnalysis")
SOURCE_DIR = BASE_DIR / "Source"
DATASET_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# Количество кадров из одного ролика
FRAMES_PER_VIDEO = 8

# Пока работаем только с одним тестовым роликом
VIDEO_FILES = ["082324AA.MP4"]


def extract_frames(video_path):
    """Извлечение кадров с сохранением исходного разрешения."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Cannot open video: {video_path.name}")
        return []

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if frame_count <= 0 or fps <= 0:
        print(f"Invalid video metadata: {video_path.name}")
        cap.release()
        return []

    # Берём кадры внутри ролика, избегая самого начала и конца
    indices = [
        round((i + 1) * (frame_count - 1) / (FRAMES_PER_VIDEO + 1))
        for i in range(FRAMES_PER_VIDEO)
    ]

    records = []

    for number, frame_index in enumerate(indices, start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            print(f"Cannot read frame {frame_index}")
            continue

        filename = (
            f"{video_path.stem}_"
            f"frame_{number:02d}_"
            f"{frame_index:06d}.png"
        )

        output_path = IMAGE_DIR / filename

        if not cv2.imwrite(str(output_path), frame):
            print(f"Cannot save: {filename}")
            continue

        height, width = frame.shape[:2]

        records.append({
            "video": video_path.name,
            "image": filename,
            "frame_index": frame_index,
            "time_seconds": round(frame_index / fps, 3),
            "width": width,
            "height": height,
        })

        print(
            f"Saved: {filename} "
            f"({width}x{height}, "
            f"{frame_index / fps:.2f} s)"
        )

    cap.release()
    return records


def main():
    all_records = []

    for filename in VIDEO_FILES:
        video_path = SOURCE_DIR / filename

        if not video_path.exists():
            print(f"File not found: {video_path}")
            continue

        print(f"\nProcessing: {filename}")
        all_records.extend(extract_frames(video_path))

    # Сохраняем сведения об исходных кадрах.
    # Координаты будущей разметки будут относиться
    # к полному исходному изображению.
    metadata_path = DATASET_DIR / "frames_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            all_records,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"\nExtracted frames: {len(all_records)}")
    print(f"Dataset directory: {IMAGE_DIR}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
