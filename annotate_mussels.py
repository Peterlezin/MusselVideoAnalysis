
import cv2
import json
import ctypes
import numpy as np
from pathlib import Path

# ------------------------------------------------------------
# Каталоги и настройки
# ------------------------------------------------------------

BASE = Path(r"D:\MusselVideoAnalysis")
IMAGE_DIR = BASE / "dataset" / "images"
LABEL_DIR = BASE / "dataset" / "labels"
STATE_DIR = BASE / "dataset" / "annotation_state"

LABEL_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

IMAGES = sorted(IMAGE_DIR.glob("*.png"))

THRESHOLD = 78
MIN_AREA = 342
MAX_AREA = 1483
BLUR = 1
MORPHOLOGY = 1

MAX_WIDTH = 1200
MAX_HEIGHT = 850
HANDLE_SIZE = 20
WINDOW = "Mussel Annotation"

# ------------------------------------------------------------
# Состояние редактора
# ------------------------------------------------------------

current_index = 0
frame = None
objects = []
roi = None
last_roi = None
scale = 1.0

drag_mode = None
drag_start = None
drag_original_roi = None
drag_changed = False

add_start = None
add_end = None

# ------------------------------------------------------------
# Системные курсоры Windows
# ------------------------------------------------------------

user32 = ctypes.windll.user32

user32.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
user32.LoadCursorW.restype = ctypes.c_void_p
user32.SetCursor.argtypes = [ctypes.c_void_p]
user32.SetCursor.restype = ctypes.c_void_p

CURSORS = {
    "normal": 32512,
    "horizontal": 32644,
    "vertical": 32645,
    "diag_nwse": 32642,
    "diag_nesw": 32643,
}

cursor_handles = {
    name: user32.LoadCursorW(None, cursor_id)
    for name, cursor_id in CURSORS.items()
}


def set_cursor(name):
    handle = cursor_handles.get(name)
    if handle:
        user32.SetCursor(handle)


# ------------------------------------------------------------
# Служебные функции
# ------------------------------------------------------------

def state_path():
    return STATE_DIR / (IMAGES[current_index].stem + ".json")


def label_path():
    return LABEL_DIR / (IMAGES[current_index].stem + ".txt")


def clamp(value, low, high):
    return max(low, min(value, high))


def normalize_roi(rect):
    height, width = frame.shape[:2]
    x, y, w, h = [int(round(v)) for v in rect]

    x = clamp(x, 0, width - 1)
    y = clamp(y, 0, height - 1)
    w = clamp(w, 1, width - x)
    h = clamp(h, 1, height - y)

    return [x, y, w, h]


def point_to_original(x, y):
    return (
        int(round(x / scale)),
        int(round(y / scale))
    )


def make_object(contour):
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return None

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])

    return {
        "contour": contour,
        "center": [cx, cy],
        "excluded": False
    }


# ------------------------------------------------------------
# Сегментация
# ------------------------------------------------------------

def make_binary(image):
    """Бинаризация полного кадра без изменения координат."""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if BLUR > 0:
        size = 2 * BLUR + 1
        gray = cv2.GaussianBlur(gray, (size, size), 0)

    _, binary = cv2.threshold(
        gray, THRESHOLD, 255, cv2.THRESH_BINARY_INV
    )

    if MORPHOLOGY > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
            iterations=MORPHOLOGY
        )

    return binary


def segment():
    """Поиск объектов только внутри виртуальной ROI."""

    binary = make_binary(frame)
    x, y, w, h = roi

    mask = np.zeros(binary.shape, dtype=np.uint8)
    mask[y:y+h, x:x+w] = 255

    binary = cv2.bitwise_and(binary, mask)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if not MIN_AREA <= area <= MAX_AREA:
            continue

        obj = make_object(contour)

        if obj is not None:
            result.append(obj)

    result.sort(
        key=lambda obj: (
            obj["center"][1],
            obj["center"][0]
        )
    )

    return result


# ------------------------------------------------------------
# Добавление пропущенной мидии
# ------------------------------------------------------------

def add_object_from_rectangle(p1, p2):
    """
    Повторная сегментация внутри выделенного прямоугольника.
    Выбирается крупнейший подходящий контур.
    Координаты остаются абсолютными.
    """

    global objects

    height, width = frame.shape[:2]

    x1 = clamp(min(p1[0], p2[0]), 0, width - 1)
    y1 = clamp(min(p1[1], p2[1]), 0, height - 1)
    x2 = clamp(max(p1[0], p2[0]), 0, width)
    y2 = clamp(max(p1[1], p2[1]), 0, height)

    if x2 - x1 < 5 or y2 - y1 < 5:
        return

    # Добавлять разрешено только внутри ROI.
    rx, ry, rw, rh = roi

    x1 = max(x1, rx)
    y1 = max(y1, ry)
    x2 = min(x2, rx + rw)
    y2 = min(y2, ry + rh)

    if x2 <= x1 or y2 <= y1:
        print("Selection outside ROI.")
        return

    binary = make_binary(frame)

    # Вырезаем только рабочий массив для локального поиска.
    # Полученные контуры затем переводятся в полные координаты.
    region = binary[y1:y2, x1:x2].copy()

    contours, _ = cv2.findContours(
        region,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print("No contour found in selection.")
        return

    # В ручном режиме не применяем глобальный фильтр
    # максимальной площади: пропущенная мидия может быть крупнее.
    candidates = [
        c for c in contours
        if cv2.contourArea(c) >= 10
    ]

    if not candidates:
        print("No suitable contour found.")
        return

    contour = max(candidates, key=cv2.contourArea)

    # Перевод локальных координат в абсолютные.
    contour = contour.copy()
    contour[:, :, 0] += x1
    contour[:, :, 1] += y1

    obj = make_object(contour)

    if obj is None:
        print("Invalid contour.")
        return

    # Не добавляем повторно уже существующий объект.
    cx, cy = obj["center"]

    for existing in objects:
        if cv2.pointPolygonTest(
            existing["contour"], (float(cx), float(cy)), False
        ) >= 0:
            print("Object already exists at this position.")
            return

    objects.append(obj)

    print(
        f"Added object {len(objects)} "
        f"at ({cx}, {cy})"
    )


# ------------------------------------------------------------
# Сохранение и восстановление
# ------------------------------------------------------------

def save_state():
    data = {
        "image": IMAGES[current_index].name,
        "roi": roi,
        "objects": []
    }

    for obj in objects:
        data["objects"].append({
            "contour": obj["contour"].reshape(-1, 2).tolist(),
            "center": obj["center"],
            "excluded": obj["excluded"]
        })

    with open(state_path(), "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_state():
    global roi, objects

    path = state_path()

    if not path.exists():
        return False

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        roi = normalize_roi(data["roi"])
        restored = []

        for item in data["objects"]:
            contour = np.array(
                item["contour"], dtype=np.int32
            ).reshape(-1, 1, 2)

            restored.append({
                "contour": contour,
                "center": item["center"],
                "excluded": item["excluded"]
            })

        objects = restored
        return True

    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Cannot restore state: {error}")
        return False


def save_yolo():
    """Экспорт полигонов в YOLO Segmentation."""

    height, width = frame.shape[:2]
    lines = []

    for obj in objects:
        if obj["excluded"]:
            continue

        contour = obj["contour"]

        epsilon = 0.002 * cv2.arcLength(contour, True)

        polygon = cv2.approxPolyDP(
            contour, epsilon, True
        ).reshape(-1, 2)

        if len(polygon) < 3:
            continue

        coordinates = []

        for x, y in polygon:
            coordinates.extend([
                f"{x / width:.6f}",
                f"{y / height:.6f}"
            ])

        lines.append("0 " + " ".join(coordinates))

    with open(label_path(), "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print(f"Saved: {label_path().name}, objects: {len(lines)}")


# ------------------------------------------------------------
# Отображение
# ------------------------------------------------------------

def show_frame():
    global scale

    if frame is None:
        return

    canvas = frame.copy()

    for number, obj in enumerate(objects, start=1):
        cx, cy = obj["center"]

        color = (
            (0, 0, 255)
            if obj["excluded"]
            else (0, 255, 0)
        )

        cv2.drawContours(
            canvas, [obj["contour"]], -1, color, 3
        )

        position = (cx + 12, cy - 12)

        cv2.putText(
            canvas, str(number), position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82, (0, 0, 0), 4, cv2.LINE_AA
        )

        cv2.putText(
            canvas, str(number), position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82, color, 2, cv2.LINE_AA
        )

    # Рамка ROI
    x, y, w, h = roi

    cv2.rectangle(
        canvas, (x, y), (x+w, y+h),
        (0, 255, 255), 3
    )

    for hx, hy in [
        (x, y), (x+w, y),
        (x, y+h), (x+w, y+h)
    ]:
        cv2.circle(
            canvas, (hx, hy), 7,
            (0, 255, 255), -1
        )

    # Прямоугольник ручного добавления
    if add_start is not None and add_end is not None:
        cv2.rectangle(
            canvas, add_start, add_end,
            (255, 255, 0), 3
        )

    accepted = sum(
        not obj["excluded"] for obj in objects
    )

    status = (
        f"Frame {current_index+1}/{len(IMAGES)}  "
        f"Detected: {len(objects)}  "
        f"Accepted: {accepted}"
    )

    cv2.rectangle(
        canvas, (0, 0), (1450, 65),
        (0, 0, 0), -1
    )

    cv2.putText(
        canvas, status, (20, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85, (255, 255, 255), 2
    )

    height, width = canvas.shape[:2]

    scale = min(
        MAX_WIDTH / width,
        MAX_HEIGHT / height,
        1.0
    )

    preview = cv2.resize(
        canvas,
        (
            round(width * scale),
            round(height * scale)
        ),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(WINDOW, preview)


# ------------------------------------------------------------
# Определение границ ROI
# ------------------------------------------------------------

def get_roi_handle(px, py):
    x, y, w, h = roi

    left, right = x, x+w
    top, bottom = y, y+h

    tolerance = HANDLE_SIZE / scale

    near_left = abs(px-left) <= tolerance
    near_right = abs(px-right) <= tolerance
    near_top = abs(py-top) <= tolerance
    near_bottom = abs(py-bottom) <= tolerance

    inside_x = left-tolerance <= px <= right+tolerance
    inside_y = top-tolerance <= py <= bottom+tolerance

    if near_left and near_top:
        return "top_left"

    if near_right and near_top:
        return "top_right"

    if near_left and near_bottom:
        return "bottom_left"

    if near_right and near_bottom:
        return "bottom_right"

    if near_left and inside_y:
        return "left"

    if near_right and inside_y:
        return "right"

    if near_top and inside_x:
        return "top"

    if near_bottom and inside_x:
        return "bottom"

    # Внутри ROI перемещение рамки запрещено.
    return None


def cursor_for_handle(handle):
    mapping = {
        "left": "horizontal",
        "right": "horizontal",
        "top": "vertical",
        "bottom": "vertical",
        "top_left": "diag_nwse",
        "bottom_right": "diag_nwse",
        "top_right": "diag_nesw",
        "bottom_left": "diag_nesw"
    }

    return mapping.get(handle, "normal")


def update_roi_from_drag(px, py):
    global roi, drag_changed

    sx, sy = drag_start
    dx, dy = px-sx, py-sy

    x, y, w, h = drag_original_roi

    left, right = x, x+w
    top, bottom = y, y+h

    height, width = frame.shape[:2]

    if "left" in drag_mode:
        left = clamp(left+dx, 0, right-1)

    if "right" in drag_mode:
        right = clamp(right+dx, left+1, width)

    if "top" in drag_mode:
        top = clamp(top+dy, 0, bottom-1)

    if "bottom" in drag_mode:
        bottom = clamp(bottom+dy, top+1, height)

    new_roi = [
        int(left), int(top),
        int(right-left), int(bottom-top)
    ]

    if new_roi != roi:
        roi = new_roi
        drag_changed = True


# ------------------------------------------------------------
# Мышь
# ------------------------------------------------------------

def mouse_callback(event, x, y, flags, userdata):
    global drag_mode, drag_start
    global drag_original_roi, drag_changed
    global add_start, add_end, objects

    if frame is None:
        return

    px, py = point_to_original(x, y)
    handle = get_roi_handle(px, py)

    if event == cv2.EVENT_MOUSEMOVE:

        if drag_mode is not None:
            update_roi_from_drag(px, py)
            show_frame()
            set_cursor(cursor_for_handle(drag_mode))

        elif add_start is not None:
            add_end = (px, py)
            show_frame()

        else:
            set_cursor(cursor_for_handle(handle))

    elif event == cv2.EVENT_LBUTTONDOWN:

        if handle is not None:
            drag_mode = handle
            drag_start = (px, py)
            drag_original_roi = roi.copy()
            drag_changed = False
            set_cursor(cursor_for_handle(handle))
            return

        # Внутри ROI выбираем объекты.
        for obj in objects:
            if cv2.pointPolygonTest(
                obj["contour"], (px, py), False
            ) >= 0:
                obj["excluded"] = not obj["excluded"]
                show_frame()
                return

    elif event == cv2.EVENT_LBUTTONUP:

        if drag_mode is not None:
            update_roi_from_drag(px, py)
            drag_mode = None

            if drag_changed:
                objects = segment()
                drag_changed = False
                print("ROI changed. Detection recalculated.")

            show_frame()
            set_cursor(cursor_for_handle(get_roi_handle(px, py)))

    elif event == cv2.EVENT_RBUTTONDOWN:

        if handle is None:
            add_start = (px, py)
            add_end = (px, py)

    elif event == cv2.EVENT_RBUTTONUP:

        if add_start is not None:
            add_end = (px, py)
            add_object_from_rectangle(add_start, add_end)

            add_start = None
            add_end = None
            show_frame()


# ------------------------------------------------------------
# Кадры
# ------------------------------------------------------------

def load_frame():
    global frame, roi, objects, last_roi

    path = IMAGES[current_index]
    frame = cv2.imread(str(path))

    if frame is None:
        print(f"Cannot read: {path.name}")
        return False

    if load_state():
        print(f"Restored: {path.name}")

    else:
        if last_roi is not None:
            roi = normalize_roi(last_roi)
        else:
            height, width = frame.shape[:2]
            roi = [0, 0, width, height]

        objects = segment()
        print(f"New: {path.name}, detected: {len(objects)}")

    last_roi = roi.copy()
    show_frame()
    return True


def change_frame(direction):
    global current_index, last_roi

    next_index = current_index + direction

    if not 0 <= next_index < len(IMAGES):
        return

    save_state()
    last_roi = roi.copy()
    current_index = next_index
    load_frame()


# ------------------------------------------------------------
# Запуск
# ------------------------------------------------------------

def main():
    if not IMAGES:
        print("No images found.")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, mouse_callback)

    if not load_frame():
        cv2.destroyAllWindows()
        return

    print("ROI: Drag borders or corners")
    print("Left click: Exclude / restore")
    print("Right drag: Add missing object")
    print("Left / Right arrows: Change frame")
    print("Ctrl+S: Save annotation")
    print("ESC: Exit")

    while True:
        key = cv2.waitKeyEx(50)

        if key == 2555904:
            change_frame(1)

        elif key == 2424832:
            change_frame(-1)

        elif key == 19:
            save_state()
            save_yolo()
            print("Annotation saved.")

        elif key == 27:
            save_state()
            break

        if cv2.getWindowProperty(
            WINDOW, cv2.WND_PROP_VISIBLE
        ) < 1:
            save_state()
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
