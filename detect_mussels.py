
import cv2
import numpy as np
import json
from pathlib import Path

# Пути к исходному видео и результатам
BASE_DIR = Path(r"D:\MusselVideoAnalysis")
VIDEO_PATH = BASE_DIR / "Source" / "082324AA.MP4"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Размеры окон просмотра
DISPLAY_WIDTH = 1100
DISPLAY_HEIGHT = 800

WINDOW_RESULT = "Mussel Detection"
WINDOW_SETTINGS = "Detection Settings"
WINDOW_ROI = "Select ROI"

# Состояние программы
excluded = set()
objects = []
roi = None
frame = None
scale = 1.0
display_image = None
last_parameters = None


def resize_for_display(image):
    """Масштабирование с сохранением пропорций."""
    h, w = image.shape[:2]
    factor = min(DISPLAY_WIDTH / w, DISPLAY_HEIGHT / h, 1.0)
    new_w = max(1, round(w * factor))
    new_h = max(1, round(h * factor))
    resized = cv2.resize(
        image, (new_w, new_h), interpolation=cv2.INTER_AREA
    )
    return resized, factor


def get_parameters():
    """Получение значений ползунков."""
    return (
        cv2.getTrackbarPos("Threshold", WINDOW_SETTINGS),
        cv2.getTrackbarPos("Min area", WINDOW_SETTINGS),
        cv2.getTrackbarPos("Max area", WINDOW_SETTINGS),
        cv2.getTrackbarPos("Blur", WINDOW_SETTINGS),
        cv2.getTrackbarPos("Morphology", WINDOW_SETTINGS),
    )


def detect(parameters):
    """Поиск объектов внутри виртуальной ROI."""
    threshold, min_area, max_area, blur, morphology = parameters

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Нечётное ядро для размытия
    blur_size = 2 * blur + 1
    if blur_size > 1:
        gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)

    _, binary = cv2.threshold(
        gray, threshold, 255, cv2.THRESH_BINARY_INV
    )

    # Морфологическая обработка
    if morphology > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, kernel,
            iterations=morphology
        )

    # ROI используется только как маска.
    # Координаты объектов остаются координатами полного кадра.
    x, y, w, h = roi
    roi_mask = np.zeros(gray.shape, dtype=np.uint8)
    roi_mask[y:y + h, x:x + w] = 255
    binary = cv2.bitwise_and(binary, roi_mask)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detected = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area or area > max_area:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        detected.append({
            "contour": contour,
            "center": (cx, cy),
            "area": area,
        })

    # Постоянный порядок нумерации для текущего набора объектов
    detected.sort(
        key=lambda obj: (obj["center"][1], obj["center"][0])
    )

    for number, obj in enumerate(detected, start=1):
        obj["id"] = number

    return detected, binary


def draw_result():
    """Отображение найденных и исключённых объектов."""
    global display_image, scale

    canvas = frame.copy()

    for obj in objects:
        number = obj["id"]
        contour = obj["contour"]
        cx, cy = obj["center"]

        if number in excluded:
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)

        cv2.drawContours(canvas, [contour], -1, color, 3)

        # Номер выводим рядом с центром объекта
        cv2.putText(
            canvas, str(number),
            (cx + 12, cy - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 0, 0), 4, cv2.LINE_AA
        )
        cv2.putText(
            canvas, str(number),
            (cx + 12, cy - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2, cv2.LINE_AA
        )

    total = len(objects)
    accepted = total - len(excluded)

    # Информационная строка
    status = (
        f"Detected: {total}   "
        f"Excluded: {len(excluded)}   "
        f"Mussels: {accepted}"
    )

    cv2.rectangle(canvas, (0, 0), (1100, 65), (0, 0, 0), -1)
    cv2.putText(
        canvas, status, (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85, (255, 255, 255), 2, cv2.LINE_AA
    )

    display_image, scale = resize_for_display(canvas)
    cv2.imshow(WINDOW_RESULT, display_image)


def mouse_callback(event, x, y, flags, userdata):
    """Исключение или восстановление объекта щелчком мыши."""
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Перевод координат окна в координаты исходного кадра
    original_x = x / scale
    original_y = y / scale

    selected = None
    best_distance = float("inf")

    for obj in objects:
        contour = obj["contour"]

        # Сначала проверяем попадание внутрь контура
        inside = cv2.pointPolygonTest(
            contour, (original_x, original_y), False
        )

        if inside >= 0:
            selected = obj["id"]
            break

        # Допускаем щелчок рядом с центром небольшой мидии
        cx, cy = obj["center"]
        distance = np.hypot(original_x - cx, original_y - cy)

        if distance < 25 and distance < best_distance:
            best_distance = distance
            selected = obj["id"]

    if selected is not None:
        if selected in excluded:
            excluded.remove(selected)
        else:
            excluded.add(selected)

        draw_result()


def save_results(parameters):
    """Сохранение изображения и списка обнаружений."""
    output_image = RESULT_DIR / "detection_review.jpg"
    output_json = RESULT_DIR / "detection_review.json"

    # Сохраняем изображение с контурами и номерами
    cv2.imwrite(str(output_image), display_image)

    records = []

    for obj in objects:
        cx, cy = obj["center"]
        records.append({
            "id": obj["id"],
            "center_x": cx,
            "center_y": cy,
            "area_px": obj["area"],
            "excluded": obj["id"] in excluded,
        })

    data = {
        "video": VIDEO_PATH.name,
        "frame_index": 0,
        "frame_width": frame.shape[1],
        "frame_height": frame.shape[0],
        "roi": {
            "x": roi[0],
            "y": roi[1],
            "width": roi[2],
            "height": roi[3],
        },
        "parameters": {
            "threshold": parameters[0],
            "min_area": parameters[1],
            "max_area": parameters[2],
            "blur": parameters[3],
            "morphology": parameters[4],
        },
        "detected": len(objects),
        "excluded": len(excluded),
        "accepted": len(objects) - len(excluded),
        "objects": records,
    }

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    print("Results saved:")
    print(output_image)
    print(output_json)


def main():
    global frame, roi, objects, last_parameters

    capture = cv2.VideoCapture(str(VIDEO_PATH))

    if not capture.isOpened():
        print("Error: Cannot open video.")
        return

    success, frame = capture.read()
    capture.release()

    if not success:
        print("Error: Cannot read video frame.")
        return

    # Выбор ROI на уменьшенном изображении
    preview, preview_scale = resize_for_display(frame)

    selected = cv2.selectROI(
        WINDOW_ROI, preview,
        showCrosshair=True, fromCenter=False
    )
    cv2.destroyWindow(WINDOW_ROI)

    px, py, pw, ph = selected

    if pw == 0 or ph == 0:
        print("ROI selection cancelled.")
        return

    x = round(px / preview_scale)
    y = round(py / preview_scale)
    w = round(pw / preview_scale)
    h = round(ph / preview_scale)

    # Ограничиваем ROI размерами исходного кадра
    x = max(0, min(x, frame.shape[1] - 1))
    y = max(0, min(y, frame.shape[0] - 1))
    w = max(1, min(w, frame.shape[1] - x))
    h = max(1, min(h, frame.shape[0] - y))

    roi = (x, y, w, h)

    cv2.namedWindow(WINDOW_RESULT, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(WINDOW_SETTINGS, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_SETTINGS, 550, 280)

    # Значения по умолчанию взяты из последнего скриншота
    cv2.createTrackbar(
        "Threshold", WINDOW_SETTINGS, 78, 255, lambda v: None
    )
    cv2.createTrackbar(
        "Min area", WINDOW_SETTINGS, 342, 10000, lambda v: None
    )
    cv2.createTrackbar(
        "Max area", WINDOW_SETTINGS, 1483, 20000, lambda v: None
    )
    cv2.createTrackbar(
        "Blur", WINDOW_SETTINGS, 1, 10, lambda v: None
    )
    cv2.createTrackbar(
        "Morphology", WINDOW_SETTINGS, 1, 5, lambda v: None
    )

    cv2.setMouseCallback(WINDOW_RESULT, mouse_callback)

    print("Left click: Exclude / restore object")
    print("S: Save results")
    print("Q or ESC: Exit")
    print("Changing detection settings resets exclusions.")

    while True:
        parameters = get_parameters()

        if parameters != last_parameters:
            objects, _ = detect(parameters)

            # Номера могут измениться после перенастройки.
            # Поэтому прежние ручные исключения сбрасываем.
            excluded.clear()
            last_parameters = parameters
            draw_result()

        key = cv2.waitKey(50) & 0xFF

        if key == ord("s"):
            save_results(parameters)

        elif key == ord("q") or key == 27:
            break

        # Выход, если окно результата закрыто
        if cv2.getWindowProperty(
            WINDOW_RESULT, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
