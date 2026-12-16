# CenterNet: объекты как точки

**Улучшенное описание модели обнаружения объектов.**
Статья: *Objects as Points* — Xingyi Zhou, Dequan Wang, Philipp Krähenbühl (UT Austin), arXiv:1904.07850, 2019.
Исходный код: [github.com/xingyizhou/CenterNet](https://github.com/xingyizhou/CenterNet) (MIT).

---

CenterNet — это одностадийный детектор, который представляет объект **одной точкой** — центром его bounding box. Сеть находит центры методом keypoint estimation (карта тепловых пиков) и в этой же точке регрессирует все остальные свойства объекта: ширину/высоту бокса, субпиксельное смещение, а при расширении задачи — 3D-параметры и позу человека. Никаких anchor-боксов и post-processing вроде NMS не требуется: один прямой проход сети — и детекции готовы. На COCO модель даёт 28.1% AP при 142 FPS и 45.1% AP при мультимасштабном тестировании, а тот же фреймворк без переделок работает для 3D-детекции (KITTI) и оценки позы.

---

## 1. Проблема: почему не якоря

Классические детекторы (Faster R-CNN, SSD, YOLOv2/v3) ищут объекты так: размеченная сетка anchor-боксов перекрывает изображение почти наискось (в Fast R-CNN — сотни тысяч кандидатов на картинку), каждый якорь классифицируется, боксы регрессируются, дубликаты убираются NMS.

Минусы такого подхода:

- **избыточность**: огромное число якорей на объект, большинство — фоновые;
- **post-processing**: NMS — дополнительная эвристика, не дифференцируемая и замедляющая вывод;
- **дизайн-гипотезы**: масштаб, соотношение сторон и число якорей надо подбирать вручную.

CenterNet предлагает вместо бокса рассматривать объект как **одну точку** — центр bounding box. Задача детекции превращается в задачу оценки ключевых точек (keypoint estimation), хорошо изученную в оценке позы человека.

## 2. Идея модели

Сеть получает изображение $I \in \mathbb{R}^{W \times H \times 3}$ и возвращает для каждого класса $c$ набор детекций $\{(p_i, s_i)\}_{i=1}^{N}$: центр $p \in \mathbb{R}^2$ и размер бокса $s \in \mathbb{R}^2$.

Модель выдаёт три карты в downsampling-пространстве с шагом $R = 4$:

| Выход | Размерность | Что кодирует |
|---|---|---|
| Heatmap $\hat{Y} \in [0,1]^{\frac{W}{R} \times \frac{H}{R} \times C}$ | по классам | тепловой отклик в каждой точке: насколько вероятно, что здесь центр объекта класса $c$ |
| Size $\hat{S} \in \mathbb{R}^{\frac{W}{R} \times \frac{H}{R} \times 2}$ | 2 канала | ширина и высота объекта (относительно шага $R$) |
| Offset $\hat{O} \in \mathbb{R}^{\frac{W}{R} \times \frac{H}{R} \times 2}$ | 2 канала | субпиксельная поправка центра |

Каждый локальный максимум (пик) heatmap, значение которого выше соседей в окне $3 \times 3$, — кандидат на центр объекта с уверенностью $\hat{w} = \hat{Y}_{\hat{p}}$ и размером $\hat{s} = \hat{S}_{\hat{p}}$.

## 3. Архитектура

CenterNet состоит из трёх частей:

1. **Backbone** (feature extractor): Hourglass-104, DLA-34 или ResNet-18/101 — извлекают признаки из изображения.
2. **Upsampling-голова**: повышает разрешение до шага 4 (у DLA — DLA-up, у ResNet — transposed convolutions; в DLA дополнительно применяются deformable convolutions).
3. **Головы предсказаний**: три общих головы поверх feature map — heatmap (C каналов), offset (2) и size (2). Все они разделяют один и тот же feature map, поэтому модель остаётся полностью свёрточной и end-to-end дифференцируемой.

Никаких anchor'ов нет — сеть предсказывает только то, что нужно для центров и размеров.

## 4. Разметка и обучение

### 4.1. Ground-truth heatmap

Для объекта с центром $p = \left( \frac{x_{min}+x_{max}}{2}, \frac{y_{min}+y_{max}}{2} \right)$ координата в downsampling-пространстве:

$$\tilde{p} = \left\lfloor \frac{p}{R} \right\rfloor$$

В ground-truth heatmap $Y \in [0,1]^{\frac{W}{R} \times \frac{H}{R} \times C}$ в точке $\tilde{p}$ ставится гауссиана:

$$Y_{xyc} = \exp\left( -\frac{(x - \tilde{p}_x)^2 + (y - \tilde{p}_y)^2}{2\sigma_p^2} \right)$$

Радиус $\sigma_p$ подбирается адаптивно к размеру объекта так, чтобы гауссова «коробка» вокруг центра давала IoU = 0.3 с реальным боксом. Если гауссианы двух объектов перекрываются, берётся попиксельный максимум.

### 4.2. Loss для heatmap: penalty-reduced focal loss

Обучение идёт с изменённым focal loss (в духе CornerNet), который «штрафует за ошибки у настоящих центров меньше, чем далеко от них»:

$$L_k = \frac{-1}{N} \sum_{xyc}
\begin{cases}
(1 - \hat{Y}_{xyc})^{\alpha} \log(\hat{Y}_{xyc}) & \text{если } Y_{xyc} = 1 \\
(1 - Y_{xyc})^{\beta} (\hat{Y}_{xyc})^{\alpha} \log(1 - \hat{Y}_{xyc}) & \text{иначе}
\end{cases}$$

где $N$ — число ключевых точек (объектов) на изображении, а $\alpha = 2$ и $\beta = 4$ — гиперпараметры. Слагаемое $(1 - Y_{xyc})^{\beta}$ ослабляет штраф возле центров, поэтому обучению не мешает близкие объекты.

### 4.3. Offset: субпиксельная поправка

Шаг сетки $R = 4$ квантует координаты центра: точка $p = (123, 200)$ после $\lfloor \cdot \rfloor$ превращается в $\tilde{p} = (30, 50)$, а обратный переход даёт ошибку 3 пикселя по $x$. Поэтому сеть дополнительно регрессирует поправку:

$$\hat{O}_{\tilde{p}} = \frac{p}{R} - \tilde{p}$$

Обучается только в позициях центров (только на «позитивных» точках) по L1:

$$L_{off} = \frac{1}{N} \sum_{k=1}^{N} \left| \hat{O}_{\tilde{p}_k} - O_{\tilde{p}_k} \right|$$

### 4.4. Size: регрессия ширины и высоты

Аналогично по L1 в точках центров:

$$L_{size} = \frac{1}{N} \sum_{k=1}^{N} \left| \hat{S}_{\tilde{p}_k} - s_k \right|$$

### 4.5. Итоговый loss

$$L_{det} = L_k + \lambda_{size} L_{size} + \lambda_{off} L_{off}, \qquad \lambda_{size} = \lambda_{off} = 0.1$$

## 5. Инференс и декодирование

Вместо NMS используется очень дешёвая альтернатива: к каждой heatmap применяется **max-pool $3 \times 3$**, и пиком считается точка, равная максимуму в своём окне. Берётся топ-$k$ пиков ($k = 100$) со значением выше порога $\tau = 0.3$ — из-за сильной разреженности heatmap ложных срабатываний почти нет.

Декодирование бокса из пика:

$$\left( \tilde{p}_x + \Delta x - \frac{w}{2},\; \tilde{p}_y + \Delta y - \frac{h}{2},\; \tilde{p}_x + \Delta x + \frac{w}{2},\; \tilde{p}_y + \Delta y + \frac{h}{2} \right)$$

где $(\Delta x, \Delta y) = \hat{O}_{\tilde{p}}$ — offset, а $(w, h) = \hat{S}_{\tilde{p}}$ — размер. Итог: боксы $(x_1, y_1, x_2, y_2, score)$.

## 6. Расширения: 3D-детекция и поза

Достоинство подхода — единый фреймворк: меняются только головы поверх feature map.

| Задача | Дополнительные головы | Датасет |
|---|---|---|
| 2D-детекция | heatmap, offset, size | COCO |
| 3D-детекция | + depth $t$, ориентация $(\sin, \cos)$, размер 3D-бокса | KITTI |
| Поза человека | + heatmap из $2k$ ключевых точек, 2D-offset для каждой | COCO Keypoints |

Для KITTI-3D размер depth-головы — 3 бина, для ориентации — 8; всё по тому же принципу регрессии «от центра».

## 7. Результаты на COCO


| Backbone | AP | FPS | Flip AP | Multi-scale AP |
|---|---|---|---|---|
| Hourglass-104 | 40.3 | 14 | 42.2 | **45.1** |
| DLA-34 | 37.4 | **52** | 39.2 | 41.7 |
| ResNet-101 | 34.6 | 45 | 36.2 | 39.3 |
| ResNet-18 | 28.1 | **142** | 30.0 | 33.2 |

CenterNet даёт лучший trade-off «точность — скорость» среди одностадийных детекторов: ResNet-18 работает в реальном времени на 142 FPS с 28.1 AP, а Hourglass-104 с мультимасштабным тестированием достигает 45.1 AP — на уровне двухстадийных детекторов.

## 8. Примеры использования

### 8.1. Официальная реализация (PyTorch)

```bash
# клонировать репозиторий и установить зависимости
git clone https://github.com/xingyizhou/CenterNet.git
cd CenterNet
pip install -r requirements.txt

# скачать веса из Model zoo (ctdet_coco_dla_2x.pth) в ./models/

# инференс на изображении / видео / веб-камере
python demo.py ctdet --demo /path/to/image.jpg --load_model ../models/ctdet_coco_dla_2x.pth
python demo.py ctdet --demo webcam --load_model ../models/ctdet_coco_dla_2x.pth
```

Использование как библиотеки:

```python
import sys
sys.path.insert(0, "/path/to/CenterNet/src/lib/")

from detectors.detector_factory import detector_factory
from opts import opts

MODEL_PATH = "/path/to/ctdet_coco_dla_2x.pth"
TASK = "ctdet"  # или 'multi_pose' для позы

opt = opts().init(f"{TASK} --load_model {MODEL_PATH}".split())
detector = detector_factory[opt.task](opt)

ret = detector.run(image_or_path)["results"]
# ret: {category_id: [[x1, y1, x2, y2, score], ...]}
```

### 8.2. TensorFlow Object Detection API

CenterNet встроен в официальный TF Object Detection API как *meta-architecture*: backbone выбирается из ResNet V1/V2, MobileNet, Hourglass, а конфигурация описывается прото-файлом `center_net.proto`. Готовую модель можно взять из TF Hub / Kaggle Models:

```python
import tensorflow_hub as hub
import tensorflow as tf

detector = hub.load(
    "https://kaggle.com/models/tensorflow/centernet-hourglass/"
    "frameworks/TensorFlow2/variations/512x512/versions/1"
)

image = tf.image.convert_image_dtype(img, tf.uint8)
out = detector(tf.expand_dims(image, 0))
# out["detection_boxes"], out["detection_classes"], out["detection_scores"]
```

### 8.3. Другие реализации

| Реализация | Описание |
|---|---|
| CenterNet-better | перенос на современный стек Detectron2 |
| keras-centernet | реализация на Keras |
| mxnet-centernet | реализация на MXNet |
| TensorRT-CenterNet | ускорение вывода через TensorRT + ONNX |
| FairMOT | CenterNet + embedding learning для трекинга нескольких людей |
| [CenterTrack](https://arxiv.org/abs/2004.01177) | продолжение авторов: онлайн-трекинг объектов в видео |
| CenterPoint | тот же подход для 3D-детекции по Lidar |

*Примечание: прямые ссылки на все форки перечислены в разделе "Third-party resources" README официального репозитория.*

## 9. Сильные и слабые стороны

**Плюсы:**

- нет якорей и NMS — один дифференцируемый проход, простота и скорость;
- универсальность: одна архитектура для 2D/3D-детекции и позы;
- нечувствительность к подбору масштабов/соотношений якорей;
- high-resolution выход (шаг 4) даёт хорошую локализацию мелких объектов.

**Минусы и ограничения:**

- объект представляется **одной точкой**: если центры двух объектов совпадают (или почти совпадают), один из них теряется — нет механизма «два объекта в одной точке»;
- качество сильно зависит от backbone: Hourglass-104 требует много памяти;
- декодирование по одному пику чувствительно к шумам heatmap на мелких объектах.