# """background.py — поиск локального низоконтрастного фона для каждой маски

# Дополнение: сохраняется не только центр, но и радиус фонового круга.

# Выход: каждая запись в instances содержит:
#     'background': {'center': (x, y), 'radius': int} или None
# """

# from __future__ import annotations

# from typing import List, Dict, Tuple, Optional
# import numpy as np
# import cv2


# def _is_background_valid(full_forbidden: np.ndarray, center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> bool:
#     h, w = shape
#     cx, cy = center
#     if cx < radius or cy < radius or cx + radius >= w or cy + radius >= h:
#         return False

#     circle = np.zeros((h, w), dtype=np.uint8)
#     cv2.circle(circle, center, radius, 255, -1)
#     overlap = cv2.bitwise_and(circle, full_forbidden)
#     return np.count_nonzero(overlap) == 0


# def find_background(
#     image: np.ndarray,
#     instances: List[Dict],
#     cfg: Dict,
# ) -> List[Dict]:
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#     h, w = gray.shape

#     init_r = cfg.get("initial_ring_radius", 40)
#     patch_r = cfg.get("patch_radius", 15)
#     angle_step = cfg.get("angle_step", 20)
#     buffer_px = cfg.get("buffer_px", 2)
#     max_r = cfg.get("max_ring_radius", 300)
#     ring_step = cfg.get("ring_step", 5)

#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * buffer_px + 1, 2 * buffer_px + 1))

#     union_all = np.zeros((h, w), dtype=np.uint8)
#     for inst in instances:
#         union_all = cv2.bitwise_or(union_all, inst["mask"].astype(np.uint8))

#     for inst in instances:
#         cell_mask = inst["mask"].astype(np.uint8)
#         buffered_current = cv2.dilate(cell_mask * 255, kernel)
#         others_mask = cv2.bitwise_and(union_all, cv2.bitwise_not(cell_mask)) * 255
#         full_forbidden = cv2.bitwise_or(buffered_current, others_mask)

#         M = cv2.moments(cell_mask)
#         if M["m00"] == 0:
#             inst["background"] = None
#             continue
#         cx = int(M["m10"] / M["m00"])
#         cy = int(M["m01"] / M["m00"])

#         best_patch: Optional[Tuple[int, int]] = None

#         for ring_r in range(init_r, max_r + 1, ring_step):
#             candidates = []
#             for angle in range(0, 360, angle_step):
#                 theta = np.deg2rad(angle)
#                 sx = int(cx + ring_r * np.cos(theta))
#                 sy = int(cy + ring_r * np.sin(theta))

#                 if not _is_background_valid(full_forbidden, (sx, sy), patch_r, (h, w)):
#                     continue

#                 circle = np.zeros_like(gray)
#                 cv2.circle(circle, (sx, sy), patch_r, 255, -1)
#                 roi = gray[circle == 255]
#                 candidates.append(((sx, sy), np.std(roi)))

#             if candidates:
#                 best_patch = min(candidates, key=lambda x: x[1])[0]
#                 break

#         if best_patch:
#             inst["background"] = {"center": best_patch, "radius": patch_r}
#         else:
#             inst["background"] = None

#     return instances



"""background.py — поиск локального низкоконтрастного фона для каждой маски
(улучшенная версия с учётом всех клеток и глобальной медианы, совместимая по формату выхода)
"""

from __future__ import annotations

from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2
from scipy import ndimage


def _is_circle_valid(forbidden_mask: np.ndarray, center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> bool:
    """Проверяет, что круг целиком внутри изображения и не пересекается с запрещённой маской."""
    h, w = shape
    cx, cy = center
    if cx < radius or cy < radius or cx + radius >= w or cy + radius >= h:
        return False
    # Быстрая проверка только в области круга (ROI)
    x1, y1 = cx - radius, cy - radius
    x2, y2 = cx + radius + 1, cy + radius + 1
    roi = forbidden_mask[y1:y2, x1:x2]
    yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
    circle_mask = (xx - radius)**2 + (yy - radius)**2 <= radius**2
    overlap = roi[circle_mask]
    return np.count_nonzero(overlap) == 0


def _build_all_cells_mask(
    prob_map: np.ndarray,
    low_threshold: float = 0.05,
    min_size: int = 10,
    close_kernel_size: int = 5
) -> np.ndarray:
    """Строит маску всех потенциальных клеток из вероятностной карты (0..1)."""
    mask = (prob_map > low_threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Удаляем слишком маленькие объекты
    labeled, num = ndimage.label(mask)
    for i in range(1, num + 1):
        if np.sum(labeled == i) < min_size:
            mask[labeled == i] = 0
    return mask


def _find_global_background_circle(
    gray: np.ndarray,
    forbidden_mask: np.ndarray,
    radius: int,
    step: int = 20
) -> Optional[Tuple[int, int]]:
    """Ищет любой круг радиуса radius, не пересекающийся с forbidden_mask."""
    h, w = gray.shape
    for y in range(radius, h - radius, step):
        for x in range(radius, w - radius, step):
            if _is_circle_valid(forbidden_mask, (x, y), radius, (h, w)):
                return (x, y)
    return None


def find_background(
    image: np.ndarray,
    instances: List[Dict],
    cfg: Dict,
    prob_map: Optional[np.ndarray] = None,   # новый опциональный аргумент, не ломает старый код
) -> List[Dict]:
    """
    Улучшенная версия поиска фона.
    Возвращает ровно тот же формат, что и исходная:
        для каждого inst добавляется inst["background"] = {"center": (x, y), "radius": r} или None
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Параметры из cfg (с значениями по умолчанию, как в оригинале)
    init_r = cfg.get("initial_ring_radius", 40)
    patch_r = cfg.get("patch_radius", 15)
    angle_step = cfg.get("angle_step", 20)
    buffer_px = cfg.get("buffer_px", 2)
    max_r = cfg.get("max_ring_radius", 300)
    ring_step = cfg.get("ring_step", 5)

    # Новые параметры (с безопасными значениями по умолчанию, не влияют на старый вызов)
    low_thresh = cfg.get("low_cell_threshold", 0.05)
    bg_tol = cfg.get("bg_intensity_tolerance", 0.30)
    bg_var_thresh = cfg.get("bg_variance_threshold", 100)

    # ========== 1. Строим полную маску всех клеток ==========
    if prob_map is not None:
        all_cells_mask = _build_all_cells_mask(prob_map, low_threshold=low_thresh)
    else:
        # Поведение как в оригинале: только маски из instances
        all_cells_mask = np.zeros((h, w), dtype=np.uint8)
        for inst in instances:
            all_cells_mask = cv2.bitwise_or(all_cells_mask, inst["mask"].astype(np.uint8))

    # ========== 2. Глобальная медиана фона (для проверки средней яркости) ==========
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cells_dilated = cv2.dilate(all_cells_mask, kernel_dilate, iterations=1)
    bg_pixels = gray[cells_dilated == 0]
    global_bg_median = np.median(bg_pixels) if len(bg_pixels) > 0 else np.median(gray)

    # ========== 3. Подготовка ядра для буфера текущей клетки ==========
    kernel_buffer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * buffer_px + 1, 2 * buffer_px + 1))

    # ========== 4. Основной цикл по клеткам ==========
    for inst in instances:
        cell_mask = inst["mask"].astype(np.uint8)

        # Буферизованная текущая клетка (как в оригинале)
        buffered_current = cv2.dilate(cell_mask * 255, kernel_buffer)

        # Другие клетки (из all_cells_mask, исключая текущую)
        others_mask = cv2.bitwise_and(all_cells_mask, cv2.bitwise_not(cell_mask)) * 255

        # Запрещённая зона для центра фонового круга
        full_forbidden = cv2.bitwise_or(buffered_current, others_mask)

        # Центроид текущей клетки
        M = cv2.moments(cell_mask)
        if M["m00"] == 0:
            inst["background"] = None
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        best_patch: Optional[Tuple[int, int]] = None
        best_std = float('inf')

        # Поиск по кольцам
        for ring_r in range(init_r, max_r + 1, ring_step):
            for angle in range(0, 360, angle_step):
                theta = np.deg2rad(angle)
                sx = int(cx + ring_r * np.cos(theta))
                sy = int(cy + ring_r * np.sin(theta))

                if not _is_circle_valid(full_forbidden, (sx, sy), patch_r, (h, w)):
                    continue

                # Вырезаем ROI и маску круга (быстрее, чем рисовать целое изображение)
                y1, y2 = sy - patch_r, sy + patch_r + 1
                x1, x2 = sx - patch_r, sx + patch_r + 1
                roi = gray[y1:y2, x1:x2]
                yy, xx = np.ogrid[:roi.shape[0], :roi.shape[1]]
                circle_mask = (xx - patch_r)**2 + (yy - patch_r)**2 <= patch_r**2
                patch_vals = roi[circle_mask]

                # Проверка дисперсии
                var = np.var(patch_vals)
                if var > bg_var_thresh:
                    continue

                # Проверка средней интенсивности (новая)
                mean_val = np.mean(patch_vals)
                if not (global_bg_median * (1 - bg_tol) <= mean_val <= global_bg_median * (1 + bg_tol)):
                    continue

                # Кандидат подходит: выбираем с минимальной дисперсией
                if var < best_std:
                    best_std = var
                    best_patch = (sx, sy)

            if best_patch is not None:
                break

        # Сохраняем результат в том же формате, что и оригинал
        if best_patch is not None:
            inst["background"] = {"center": best_patch, "radius": patch_r}
        else:
            # Fallback: ищем любой глобальный круг (не пересекающийся с all_cells_mask)
            fallback_center = _find_global_background_circle(gray, all_cells_mask, patch_r)
            if fallback_center is not None:
                inst["background"] = {"center": fallback_center, "radius": patch_r}
            else:
                inst["background"] = None

    return instances