import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

# 1. Настройка путей
DATASET_DIR = r"C:\Users\ksenia\Desktop\uni\image_recognition_uni\02_lab\dataset"
OUTPUT_DIR = r"C:\Users\ksenia\Desktop\uni\image_recognition_uni\04_lab\results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Загрузка предобученной модели Mask R-CNN
print("Загрузка модели Mask R-CNN...")
weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
model = maskrcnn_resnet50_fpn(weights=weights)
model.eval()

# Определяем устройство (GPU или CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f"Модель загружена на устройство: {device}")

# Названия классов из метаданных весов (COCO, 91 класс)
COCO_CLASSES = weights.meta['categories']

# 3. Список изображений
image_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
print(f"Найдено изображений: {len(image_files)}")

# Порог уверенности
CONFIDENCE_THRESHOLD = 0.5

# Стандартный трансформ модели (ресайз + нормализация) — вне цикла
transform = weights.transforms()

# 4. Обработка каждого изображения
for img_name in image_files:
    img_path = os.path.join(DATASET_DIR, img_name)

    img = cv2.imread(img_path)
    if img is None:
        print(f"Не удалось прочитать изображение: {img_name}")
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Конвертация numpy -> PIL (этого требует weights.transforms())
    img_pil = Image.fromarray(img_rgb)

    img_tensor = transform(img_pil).to(device)

    # Инференс
    with torch.no_grad():
        predictions = model([img_tensor])[0]

    boxes = predictions['boxes'].cpu().numpy()
    labels = predictions['labels'].cpu().numpy()
    scores = predictions['scores'].cpu().numpy()
    masks = predictions['masks'].cpu().numpy()

    h, w = img_rgb.shape[0], img_rgb.shape[1]

    # Визуализация
    fig, ax = plt.subplots(1, figsize=(10, 10))
    ax.imshow(img_rgb)

    for i in range(len(boxes)):
        if scores[i] >= CONFIDENCE_THRESHOLD:
            box = boxes[i]
            label_name = COCO_CLASSES[labels[i]]
            score = scores[i]

            # Маска [1, H_resized, W_resized] -> приводим к размеру оригинала
            mask_resized = cv2.resize(masks[i, 0], (w, h))
            mask_bool = mask_resized > 0.5

            # --- Исправление: вместо полупрозрачного чёрного слоя ---
            # строим RGBA-оверлей, у которого альфа ненулевая ТОЛЬКО внутри маски.
            # Вне объекта альфа = 0, поэтому картинка под ним не темнеет.
            color = np.random.randint(50, 255, 3)
            overlay = np.zeros((h, w, 4), dtype=np.float32)
            overlay[mask_bool, :3] = color / 255.0   # цвет объекта
            overlay[mask_bool, 3] = 0.4              # прозрачность только внутри маски
            ax.imshow(overlay, zorder=2)

            # --- Рамка ---
            rect = patches.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                linewidth=2, edgecolor='lime', facecolor='none',
                zorder=3
            )
            ax.add_patch(rect)

            # --- Подпись с классом и уверенностью ---
            ax.text(
                box[0], max(0, box[1] - 5),
                f'{label_name}: {score:.2f}',
                color='white', fontsize=10, zorder=4,
                bbox=dict(facecolor='lime', alpha=0.7, edgecolor='none', pad=2)
            )

    plt.title(f"Результат Mask R-CNN: {img_name}")
    plt.axis('off')

    # Сохранение результата
    save_path = os.path.join(OUTPUT_DIR, f"result_{img_name}")
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()

    print(f"Обработано: {img_name} -> сохранено в {OUTPUT_DIR}")

    # Отладочная информация по текущему изображению
    print("Тип данных:", img.dtype)
    print("Мин значение:", img.min())
    print("Макс значение:", img.max())

print("Обработка всех изображений успешно завершена!")
