# MusselVideoAnalysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25185544.svg)](https://doi.org/10.5281/zenodo.25185544)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Scientific software for automated video analysis of mussel behaviour and aggregation dynamics.**

[Русская версия](#русская-версия)

## Overview

MusselVideoAnalysis is a Python-based application developed for experimental marine biology and behavioural ecology at the Zoological Institute RAS. It processes top-view recordings of mussels to reconstruct individual trajectories and quantify encounters and the formation and subsequent fate of aggregations.

### Features

- Region-of-interest selection and spatial and temporal calibration.
- YOLO-based instance segmentation and individual tracking with persistent identifiers.
- Export of individual positions and shell contours.
- Tracking diagnostics, review and correction of individual trajectories.
- Detection of encounters and behavioural interactions.
- Analysis of aggregation formation, persistence, growth, merging, splitting and dissolution.
- Visualization and export of quantitative results for subsequent statistical analysis.
- Dataset inventory and temporal standardization using companion utilities, when installed.

## Installation and launch

The application was developed and used under Windows. A Python environment with compatible versions of the following packages is required: `PySide6`, `opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `ultralytics` and its PyTorch dependencies. The inventory utility additionally requires `openpyxl`.

Example setup from the repository directory (Windows Command Prompt):

```bat
py -m venv .venv-ml
.venv-ml\Scripts\python.exe -m pip install PySide6 opencv-python numpy scipy pandas matplotlib ultralytics openpyxl
```

Use a Python version supported by all required packages. The commands above are a suggested setup, not a pinned or independently validated environment specification.

**Model weights:** the current tracking pipeline requires a trained mussel segmentation model. The default model path relative to the application directory is:

```text
runs/segment/runs/mussels/tiles_v2/weights/best.pt
```

The trained weights must be available separately if they are not included in the repository. Generic pretrained YOLO weights are not a validated substitute for this model.

Launch the current graphical application using:

```bat
.venv-ml\Scripts\python.exe mussel_main_v7_1.py
```

Alternatively, use `Start.bat` if supplied with the local installation.

## Workflow and output

1. Select an experimental video and define the experimental parameters and region of interest.
2. Run individual detection and tracking.
3. Review tracking quality and correct trajectories where necessary.
4. Run behavioural and aggregation analysis.
5. Export the results for statistical processing.

Output includes CSV tables of individual trajectories and behavioural events, JSON/JSONL data and tracking diagnostics. The experimental time interval must correspond to the actual recording protocol rather than the playback frame rate of a time-lapse video. Analysis criteria and calibration should be checked for each experimental setup.

The companion inventory and standardization utilities (`mussel_inventory.py` and `mussel_standardize.py`), if available, support dataset-level processing. Back up all experimental results before using any utility that overwrites data.

## Author and citation

**Peter A. Lezin** — Zoological Institute RAS  
ORCID: [0000-0002-6699-4162](https://orcid.org/0000-0002-6699-4162)

Please cite the archived software version when using it in scientific research:

> Lezin, P. A. (2026). *MusselVideoAnalysis* (Version 7.1.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25185544

Source code: https://github.com/Peterlezin/MusselVideoAnalysis

## License

The source code is distributed under the [MIT License](LICENSE).

---

## Русская версия

**MusselVideoAnalysis — программный комплекс автоматизированного анализа поведения мидий и динамики агрегаций.**

Разработан для экспериментальных исследований в области морской биологии и поведенческой экологии в Зоологическом институте РАН. Программа предназначена для обработки видеозаписей мидий, полученных при съёмке сверху, восстановления индивидуальных траекторий и количественного анализа встреч, формирования и дальнейшей судьбы агрегаций.

### Функциональные возможности

- Выбор области анализа (ROI), пространственная и временная калибровка.
- Сегментация раковин на основе YOLO и индивидуальный трекинг с сохранением идентификаторов особей.
- Сохранение индивидуальных координат и контуров раковин.
- Диагностика качества трекинга, проверка и коррекция траекторий.
- Регистрация встреч и поведенческих взаимодействий.
- Анализ формирования, существования, роста, слияния, разделения и распада агрегаций.
- Визуализация и экспорт количественных результатов для последующего статистического анализа.
- Инвентаризация и стандартизация длительности экспериментов с помощью дополнительных утилит при их наличии.

### Установка и запуск

Программа разработана и использовалась в Windows. Необходим Python с совместимыми версиями библиотек `PySide6`, `opencv-python`, `numpy`, `scipy`, `pandas`, `matplotlib`, `ultralytics` и зависимостей PyTorch. Для утилиты инвентаризации дополнительно требуется `openpyxl`.

Пример установки из каталога программы в командной строке Windows:

```bat
py -m venv .venv-ml
.venv-ml\Scripts\python.exe -m pip install PySide6 opencv-python numpy scipy pandas matplotlib ultralytics openpyxl
```

Необходимо использовать версию Python, совместимую со всеми зависимостями. Приведённые команды являются примером настройки, а не проверенной спецификацией фиксированных версий библиотек.

**Веса модели:** для распознавания необходима обученная модель сегментации мидий. Путь к файлу весов по умолчанию:

```text
runs/segment/runs/mussels/tiles_v2/weights/best.pt
```

Если веса не входят в репозиторий, их необходимо получить отдельно. Стандартная предобученная модель YOLO не является проверенной заменой специализированной модели.

Запуск графического приложения:

```bat
.venv-ml\Scripts\python.exe mussel_main_v7_1.py
```

При наличии файла `Start.bat` можно воспользоваться им.

### Порядок работы и результаты

1. Выбор видеозаписи, задание параметров эксперимента и ROI.
2. Распознавание и индивидуальный трекинг.
3. Проверка качества и коррекция траекторий при необходимости.
4. Анализ поведенческих событий и агрегаций.
5. Экспорт результатов для статистической обработки.

Результаты включают таблицы CSV с индивидуальными траекториями и поведенческими событиями, данные JSON/JSONL и диагностические показатели трекинга. Временной шаг должен соответствовать реальному интервалу экспериментальной регистрации, а не частоте воспроизведения ускоренного видео. Критерии анализа и калибровку необходимо проверять для конкретной экспериментальной установки.

Дополнительные утилиты `mussel_inventory.py` и `mussel_standardize.py` при их наличии позволяют проводить инвентаризацию и стандартизацию массива. Перед использованием утилит с перезаписью данных необходимо сделать резервную копию результатов.

### Авторство и цитирование

**Peter A. Lezin** — Зоологический институт РАН.  
ORCID: [0000-0002-6699-4162](https://orcid.org/0000-0002-6699-4162)

Рекомендуемая ссылка на архивированную версию:

> Lezin, P. A. (2026). *MusselVideoAnalysis* (Version 7.1.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25185544

Исходный код: https://github.com/Peterlezin/MusselVideoAnalysis

### Лицензия

Исходный код распространяется по лицензии [MIT](LICENSE).
