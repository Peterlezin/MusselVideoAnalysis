
from pathlib import Path
import cv2

# Исходное видео
video_path = Path(r"D:\MusselVideoAnalysis\Source\082324AA.MP4")

# Папка для контрольных кадров
output_dir = Path(r"D:\MusselVideoAnalysis\frames\diagnostic")
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError(f"Не удалось открыть видео: {video_path}")

# Получаем параметры видео
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

duration = frame_count / fps if fps > 0 else 0

print("ПАРАМЕТРЫ ВИДЕО")
print("-------------------------")
print(f"Файл: {video_path.name}")
print(f"Разрешение: {width} x {height}")
print(f"Частота кадров: {fps:.3f} fps")
print(f"Количество кадров: {frame_count}")
print(f"Продолжительность: {duration:.3f} сек")

# Извлекаем контрольные кадры
if frame_count > 0:
    positions = sorted(set([
        0,
        frame_count // 4,
        frame_count // 2,
        3 * frame_count // 4,
        frame_count - 1
    ]))

    print("\nИЗВЛЕЧЕНИЕ КАДРОВ")
    print("-------------------------")

    for i, frame_number in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if success:
            timestamp = frame_number / fps if fps > 0 else 0
            filename = f"frame_{i + 1:02d}_{timestamp:.2f}s.jpg"
            output_path = output_dir / filename

            cv2.imwrite(str(output_path), frame)
            print(f"Сохранён: {filename}")
        else:
            print(f"Ошибка чтения кадра №{frame_number}")

cap.release()

print("\nПроверка завершена.")
