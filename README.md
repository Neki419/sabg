# SABG

SABG измеряет сине-зелёное окрашивание внутри найденных клеток и сравнивает его с локальным фоном. Для каждой клетки доступны исходный контур, область измерения, фон и отдельные составляющие итогового показателя.

## Быстрый старт

Из корня репозитория в окружении с Python 3.11 или 3.12 выполните

```bash
python -m pip install -e .
```

Для первого запуска понадобятся веса Mask R-CNN из репозитория `Neki419/sabg` на Hugging Face. После загрузки они остаются в локальном кеше. С кешированными весами можно работать с `HF_HUB_OFFLINE=1`. По умолчанию SABG выбирает CUDA, если она доступна, и CPU в остальных случаях.

```python
from sabg import Analyzer

analyzer = Analyzer()
result = analyzer.analyze_image("data/0000.tif")

print(result.summary)
print(result.to_dataframe()[["cell_id", "area_px", "relative_dominance"]])
result.show()
```

[Демонстрационный ноутбук](test_sabg.ipynb) показывает анализ снимка, проверку отдельной клетки и сравнение параметров. Укажите свой путь в `IMAGE`. Для пакетного примера задайте также `FOLDER`.

## От итогового числа к пикселям

`analyze_image` принимает путь или массив NumPy в формате RGB uint8 размера H × W × 3. Файлы читаются как одно цветное 8-битное изображение. Для многослойных и 16-битных TIFF заранее выберите нужный кадр и способ преобразования в RGB. Порядок каналов для массива OpenCV с BGR нужно изменить перед передачей.

```python
if result.cells:
    cell = result.get_cell(1)      # Нумерация с единицы в пределах снимка
    print(cell.confidence, cell.area, cell.background_status)
    print(cell.metrics.cell_dominance, cell.metrics.background_dominance)
    print(cell.metrics.relative_dominance)
    scores = result.score_map[cell.analysis_mask]

print(result.rejected)            # Число исключённых объектов по причинам
```

| Поле | Что измерено |
| --- | --- |
| `cell.mask` | Контур сегментированной клетки до удаления края |
| `cell.analysis_mask` | Пиксели, участвующие в измерении окрашивания |
| `cell.background_mask` | Пригодная часть кольца с исключёнными клетками и их окрестностями |
| `cell.metrics.cell`, `cell.metrics.background` | Число пикселей, доля выше порога, средний сигнал выбранных пикселей и показатель области |
| `cell.metrics.absolute_excess` | Положительная часть разности показателей клетки и фона |
| `cell.metrics.relative_dominance` | Относительное превышение сигнала клетки над фоном |

В [metrics.py](sabg/metrics.py) сигнал пикселя `S` вычисляется как произведение трёх весов HSV. Для области `R` показатель `D` равен сумме значений `S ≥ positive_pixel_threshold`, делённой на число **всех** пикселей области. Для клетки рассчитывается

```text
D_rel = max(0, D_cell − D_bg) / (1 − D_bg + ε)
```

Порог относится к пикселям. `D_rel` — непрерывный показатель отдельной клетки. Классификация клеток по этому числу потребовала бы отдельного критерия.

Если фона недостаточно, `background_mask`, `absolute_excess` и `relative_dominance` равны `None`. В отчёте остаётся причина в `background_status`. Такие клетки учитываются в общем числе, но исключаются из средних. Измеренный ноль входит в среднее. Снимки без клеток видны в `images`.

## Изменение параметров

Единые значения по умолчанию заданы в [config.py](sabg/config.py). Можно передать частичный YAML, как в [default.yaml](sabg/default.yaml), или создать настройки в Python.

```python
from sabg import Analyzer, Config

config = Config()
config.segmentation.min_confidence = 0.9
config.output.save_masks = True
config.output.diagnostics = "board"
config.save("experiment.yaml")

analyzer = Analyzer(config)       # Либо Analyzer("experiment.yaml")
result = analyzer.analyze_image("data/0000.tif")
```

Для проверки чувствительности к параметрам окрашивания достаточно пересчитать метрики на уже найденных масках.

```python
other_settings = result.config.metrics.model_copy(deep=True)
other_settings.positive_pixel_threshold = 0.25
other = result.recalculate(other_settings)
print(result.summary, other.summary)
```

`other` содержит новые измерения. Оба результата используют общие массивы исходного изображения и масок. При ручных изменениях создавайте копии массивов. После изменения параметров модели создайте новый `Analyzer`.

## Независимый запуск этапов

В [analyzer.py](sabg/analyzer.py) используется ровно эта последовательность.

```python
from sabg import (
    load_image, filter_predictions, find_backgrounds,
    calculate_score_map, calculate_cell_metrics,
)

cfg = analyzer.config
image = load_image("data/0000.tif")
predictions = analyzer.model.predict(image)
cells = filter_predictions(predictions, cfg.segmentation)
find_backgrounds(cells, cfg.background)
score_map = calculate_score_map(image, cfg.metrics)
calculate_cell_metrics(cells, score_map, cfg.metrics)
```

`find_backgrounds` и `calculate_cell_metrics` обновляют переданные клетки. При повторном определении фона зависимые измерения сбрасываются. Вызовите `calculate_cell_metrics` ещё раз.

## Просмотр и сохранение одного снимка

```python
result.show("background")
panel = result.render("dominance", draw_relative_dominance=True, dominance_max=0.01)
single = result.save("results/one_image")
```

`show` показывает изображение с помощью Matplotlib. `render` возвращает RGB-массив. Доступны `original`, `segmentation`, `background`, `score_map`, `dominance` и `all`. Изменение верхней границы шкалы `dominance_max` влияет только на отображение. Для визуального сравнения снимков используйте одинаковую шкалу. В [visualization.py](sabg/visualization.py) также есть `plot_cell_metric` и `plot_dominance_distribution`.

## Серия снимков

```python
run = analyzer.analyze_folder("data/experiment", recursive=True)
print(run.output, run.summary)
print(run.groups)
print(run.errors)
```

По умолчанию каждый запуск получает отдельную папку в `results/`. Для конкретного адреса задайте `output="results/series_01"`. Папка должна быть новой или пустой. В памяти одновременно хранятся маски одного снимка. В конце программа собирает численные таблицы всей серии.

Группа по умолчанию соответствует относительному пути папки. Например, для `gray/sample_1/0000.tif` это `gray/sample_1`. Настройка `config.output.group_depth = 1` до создания анализатора объединяет снимки по первому уровню `gray`. Файлы в корне относятся к группе `.`. Значение группы определяется организацией файлов исследователем.

| Поле группы | Как читать |
| --- | --- |
| `mean_by_image` | Среднее значений снимков. Каждый снимок с измерениями имеет одинаковый вес |
| `mean_by_cell` | Среднее по всем клеткам с определённым результатом |
| `measured_image_count`, `measured_cell_count` | Числа снимков и клеток, вошедших в соответствующие средние |

### Файлы результата

- `results.jsonl` пополняется после каждого файла. В нём сохраняются измерения или сообщение об ошибке.
- `config.yaml` и `metadata.json` фиксируют настройки, источник, время, версию программы и контрольные суммы параметров и весов.
- `cells.csv` содержит прежние 26 столбцов, `images.csv` — строки по снимкам, `groups.csv` — сводки по группам, `tasks.csv` — статусы и пути. CSV и `results.xlsx` создаются после обработки. Их можно отключить через `save_csv` и `save_excel`.
- `results.xlsx` содержит листы Summary, Groups, Images, Cells, Settings и Errors. Для серий, превышающих размер листа Excel, отключите `save_excel`.
- `analysis.log` сохраняет ход пакетной обработки и подробности ошибок.
- `save_masks` создаёт сжатые файлы NumPy в `masks/` с массивами `score_map`, `mask_1`, `analysis_1`, `background_1` и т. д. Ключ фона есть только у клеток с доступным фоном.
- `save_overlay` сохраняет контуры в `overlays/`. При `diagnostics: board` создаётся общая доска в `diagnostics/`, при `full` добавляются отдельные панели. По умолчанию выбран режим `none`.

### Продолжение обработки

```python
from sabg import Analyzer, load_run

saved = load_run("results/series_01")
print(saved.images.head(), saved.cells.head())

analyzer = Analyzer(saved.config)
run = analyzer.analyze_folder("data/experiment", output=saved.output, resume=True)
```

`load_run` открывает таблицы по журналу без запуска нейросети, в том числе после прерывания. При `resume=True` программа сверяет путь, версию, параметры, модель и содержимое уже обработанных файлов. Успешные снимки с сохранёнными файлами пропускаются. Ошибочные и новые снимки обрабатываются. Для иных параметров создайте новый запуск. Сохранённый `config.yaml` можно скопировать для нового опыта.

## Переход с прежней версии и проверка

Вместо `sabg.application.configure` и глобального сервиса используйте экземпляр `Analyzer`. Настройки `postprocessing` переехали в `segmentation`, параметры `analysis.pixel_score` и `analysis.dominance` собраны в `metrics`, настройки пакетного вывода — в `output`. Новый API использует собственную схему YAML. В корне `config.yaml` и `run_app.py` по-прежнему относятся к `sabg_old`.

Запустить тесты без интернета и скачивания весов можно из корня проекта.

```bash
python -m unittest discover -v
```

Эталон `tests/reference.json` получен из прежнего вычислительного кода на искусственном RGB-массиве и двух фиксированных предсказаниях. Тест сравнивает маски и все поля таблицы клеток.
