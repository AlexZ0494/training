import random

import cv2
import numpy
import numpy as np

from PIL import Image, ImageDraw, ImageFilter

def _gaussian_blur(img, rng, strength=3.0):
    k = max(1, int(strength))
    k = k if k % 2 == 1 else k + 1
    return cv2.GaussianBlur(img, (k, k), 0), None


def _salt_and_pepper(img, rng, amount=0.03):
    out = img.copy()
    h, w = out.shape[:2]
    n = int(amount * h * w)
    ys, xs = rng.integers(0, h, n // 2), rng.integers(0, w, n // 2)
    out[ys, xs] = 255
    ys, xs = rng.integers(0, h, n - n // 2), rng.integers(0, w, n - n // 2)
    out[ys, xs] = 0
    return out, None


def _color_salt_paper(img, rng, amount=0.05):
    out = img.copy()
    h, w = out.shape[:2]
    n = int(amount * h * w)
    idx = np.unravel_index(rng.choice(h * w, n, replace=False), (h, w))
    out[idx] = rng.integers(0, 256, size=(n, 3))
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[idx] = 255
    return out, mask


def _quantize(img, rng, factor=32):
    return (np.floor_divide(img, factor) * factor).astype(np.uint8), None


# ---------- фото-дефекты (новые) ----------

def _scratches(img, rng, min_count=5, max_count=25, max_len_frac=0.4):
    """Мелкие царапины: тонкие светлые/тёмные ломаные линии."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    out = img.astype(np.float32)
    n = int(rng.integers(min_count, max_count + 1))

    for _ in range(n):
        x, y = float(rng.uniform(0, w)), float(rng.uniform(0, h))
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.05, max_len_frac) * min(h, w)
        steps = int(length / 1.5) + 2

        for _ in range(steps):
            xi, yi = int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))
            width = int(rng.choice([1, 1, 1, 2]))
            color = rng.uniform(180, 255) if rng.random() < 0.7 else rng.uniform(0, 80)
            strength = rng.uniform(0.4, 1.0)
            r0 = max(0, yi - width // 2); r1 = min(h, yi + width // 2 + 1)
            c0 = max(0, xi - width // 2); c1 = min(w, xi + width // 2 + 1)
            out[r0:r1, c0:c1] = out[r0:r1, c0:c1] * (1 - strength) + color * strength
            mask[r0:r1, c0:c1] = 255
            angle += rng.uniform(-0.3, 0.3)
            x, y = x + np.cos(angle) * 1.5, y + np.sin(angle) * 1.5
            if not (0 <= x < w and 0 <= y < h):
                break

    return out.astype(np.uint8), mask


def _dust_and_spots(img, rng, dust_count=150, spot_count=5):
    """Пыль (мелкие точки) + пятна (мягкие эллипсы)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    out = img.astype(np.float32)

    for _ in range(dust_count):
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        r = int(rng.integers(1, 4))
        color = rng.uniform(0, 60) if rng.random() < 0.5 else rng.uniform(190, 255)
        strength = rng.uniform(0.3, 0.9)
        r0, r1 = max(0, y - r), min(h, y + r + 1)
        c0, c1 = max(0, x - r), min(w, x + r + 1)
        out[r0:r1, c0:c1] = out[r0:r1, c0:c1] * (1 - strength) + color * strength
        mask[r0:r1, c0:c1] = 255

    for _ in range(spot_count):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        rx, ry = rng.uniform(5, 25), rng.uniform(5, 25) * rng.uniform(0.5, 1.5)
        yy, xx = np.ogrid[:h, :w]
        blob = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        soft = np.clip(1.2 - blob, 0, 1)
        if rng.random() < 0.6:
            tint = np.array([110, 90, 60], dtype=np.float32)
        else:
            tint = np.array([230, 225, 200], dtype=np.float32)
        strength = rng.uniform(0.3, 0.7)
        out = out * (1 - soft[..., None] * strength) + tint * soft[..., None] * strength
        mask[soft > 0.3] = 255

    return out.astype(np.uint8), mask


def _fold_lines(img, rng, min_count=1, max_count=3):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    out = img.astype(np.float32)
    n = int(rng.integers(min_count, max_count + 1))

    for _ in range(n):
        horizontal = rng.random() < 0.5
        pos = rng.uniform(0.15, 0.85)
        intensity = rng.uniform(0.15, 0.4)
        width = int(rng.integers(2, 5))
        wavy_amp = rng.uniform(1, 4)
        wavy_freq = rng.uniform(0.005, 0.02)

        line = np.zeros((h, w), dtype=np.uint8)
        if horizontal:
            for x in range(w):
                y = int(pos * h + wavy_amp * np.sin(x * wavy_freq + rng.uniform(0, 6)))
                y0, y1 = max(0, y - width // 2), min(h, y + width // 2 + 1)
                line[y0:y1, x] = 255
        else:
            for y in range(h):
                x = int(pos * w + wavy_amp * np.sin(y * wavy_freq + rng.uniform(0, 6)))
                x0, x1 = max(0, x - width // 2), min(w, x + width // 2 + 1)
                line[y, x0:x1] = 255

        k = int(rng.integers(3, 7))
        # Теперь эта строка сработает, потому что Image и ImageFilter импортированы выше
        line_f = np.asarray(
            Image.fromarray(line).filter(ImageFilter.GaussianBlur(k)),
            dtype=np.float32
        ) / 255.0

        bright = np.array([235, 235, 225], dtype=np.float32)
        out = out * (1 - line_f[..., None] * intensity) + bright * line_f[..., None] * intensity
        mask[line_f > 0.15] = 255

        if rng.random() < 0.4:
            shift = int(rng.integers(width + 2, width + 8)) * rng.choice([-1, 1])
            dark = np.roll(line_f, shift, axis=1 if horizontal else 0)
            dark = np.clip(dark - line_f, 0, 1)
            out = out * (1 - dark[..., None] * intensity * 0.5)

    return out.astype(np.uint8), mask


def _edge_damage(img, rng, torn_min=1, torn_max=4, corner_rip_prob=0.5):
    """Повреждённые края: рваные фрагменты и стёртые уголки."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    out = img.copy()
    fill = int(rng.uniform(200, 240))

    for _ in range(int(rng.integers(torn_min, torn_max + 1))):
        side = int(rng.integers(0, 4))
        if side == 0:
            y0, y1 = 0, int(rng.uniform(0.02, 0.12) * h)
            x0 = int(rng.uniform(0, 0.6) * w); x1 = x0 + int(rng.uniform(0.1, 0.35) * w)
        elif side == 1:
            y0, y1 = h - int(rng.uniform(0.02, 0.12) * h), h
            x0 = int(rng.uniform(0, 0.6) * w); x1 = x0 + int(rng.uniform(0.1, 0.35) * w)
        elif side == 2:
            x0, x1 = 0, int(rng.uniform(0.02, 0.12) * w)
            y0 = int(rng.uniform(0, 0.6) * h); y1 = y0 + int(rng.uniform(0.1, 0.35) * h)
        else:
            x0, x1 = w - int(rng.uniform(0.02, 0.12) * w), w
            y0 = int(rng.uniform(0, 0.6) * h); y1 = y0 + int(rng.uniform(0.1, 0.35) * h)
        y0, y1 = max(0, y0), min(h, y1)
        x0, x1 = max(0, x0), min(w, x1)
        if y1 <= y0 or x1 <= x0:
            continue
        out[y0:y1, x0:x1] = fill
        mask[y0:y1, x0:x1] = 255

    if rng.random() < corner_rip_prob:
        for c in rng.choice(4, size=int(rng.integers(1, 3)), replace=False):
            size = rng.uniform(0.05, 0.18) * min(h, w)
            pts = []
            for t in np.linspace(0, 1, 12):
                a = t * np.pi / 2
                j = 1 + rng.uniform(-0.2, 0.2)
                if c == 0:   pts.append((size * j * np.cos(a), 0))
                elif c == 1: pts.append((w - size * j * np.cos(a), 0))
                elif c == 2: pts.append((w, h - size * j * np.sin(a)))
                else:        pts.append((0, h - size * j * np.sin(a)))
            poly = np.zeros((h, w), dtype=np.uint8)
            ImageDraw.Draw(Image.fromarray(poly, mode='L')).polygon(
                [(int(px), int(py)) for px, py in pts], fill=255)
            poly = np.asarray(poly, dtype=np.uint8)

            yy, xx = np.mgrid[0:h, 0:w]
            if c == 0:   region = (yy < size) & (xx < size)
            elif c == 1: region = (yy < size) & (xx >= w - size)
            elif c == 2: region = (yy >= h - size) & (xx >= w - size)
            else:        region = (yy >= h - size) & (xx < size)
            poly[~region] = 0

            out[poly > 0] = fill
            mask[poly > 0] = 255

    return out, mask


def _color_fade(img, rng):
    """Цветовой сдвиг и выцветшие тона: подъём чёрной точки, потеря
    контраста и насыщенности, сдвиг к сепии/жёлтому/зелёному, виньетка."""
    out = img.astype(np.float32) / 255.0

    black_point = rng.uniform(0.05, 0.25)
    white_clip = rng.uniform(0.85, 0.98)
    out = np.clip((out - black_point) / max(white_clip - black_point, 1e-4), 0, 1)

    sat = rng.uniform(0.4, 0.9)
    gray = out.mean(axis=2, keepdims=True)
    out = gray + (out - gray) * sat

    shifts = [
        np.array([1.10, 0.95, 0.75], dtype=np.float32),
        np.array([1.15, 1.05, 0.85], dtype=np.float32),
        np.array([0.95, 1.05, 0.90], dtype=np.float32),
        np.array([0.90, 0.95, 1.10], dtype=np.float32),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
    ]
    shift = shifts[int(rng.integers(len(shifts)))]
    out = out * shift
    if out.max() > 1:
        out = out / out.max()

    yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]]
    cx, cy = out.shape[1] / 2, out.shape[0] / 2
    d = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vignette = 1 - rng.uniform(0.05, 0.3) * np.clip(d - 0.4, 0, 1) ** 2
    out = out * vignette[..., None]

    return np.clip(out * 255, 0, 255).astype(np.uint8), None


# def pixelated(image: numpy.ndarray, prob: float=1)-> numpy.ndarray:
#     scale_factor: float = prob * 2
#
#     # Получим размеры уменьшенного изображения
#     img_with, img_heigh, _ = image.shape
#     down_width = img_with // scale_factor
#     down_height = img_heigh // scale_factor
#
#     # Уменьшили изображение
#     small_img = cv2.resize(image, (down_width, down_height))
#
#     # Увеличили обратно с сохранением квадратов пикселей
#     pixelated_img = cv2.resize(small_img, (img_with, img_heigh), interpolation=cv2.INTER_NEAREST)
#
#     return pixelated_img
#
#
# def gaus_noise(image: numpy.ndarray, prob: float=0.5) -> numpy.ndarray:
#     quality = prob // 2 if prob < 7 else 7
#     skize = tuple(quality for _ in range(2))
#     return cv2.GaussianBlur(image, ksize=skize, sigmaX=0)
#
#
# def salt_a_paper(image: numpy.ndarray, prob: float=0.5) -> numpy.ndarray:
#     s_vs_p = 0.5  # Соотношение соли (белый) к перцу (черный)
#     amount = min(prob / 10000, 0.3)
#     out = np.copy(image)
#
#     # Количество изменяемых пикселей
#     num_pixels = int(amount * image.size)
#
#     # Соль (белый шум)
#     num_salt = int(num_pixels * s_vs_p)
#     coords = [np.random.randint(0, i, num_salt) for i in image.shape]
#     out[coords[0], coords[1]] = [255, 255, 255]  # Белый
#
#     # Перец (черный шум)
#     num_pepper = num_pixels - num_salt
#     coords = [np.random.randint(0, i, num_pepper) for i in image.shape]
#     out[coords[0], coords[1]] = [0, 0, 0]  # Черный
#
#     return out
#
#
# def color_salt_paper(image: np.ndarray, prob: float = 0.5) -> np.ndarray:
#     s_vs_p = 0.5
#     amount = prob / 10000 if prob <= 3 else 0.15
#     out = np.copy(image)
#
#     # image.size — это общее число элементов (H * W * 3)
#     # image.size // 3 — число пикселей (H * W)
#     num_pixels = int(np.ceil(amount * image.size // 3 * s_vs_p))
#
#     # Генерируем случайные индексы пикселей (не элементов!)
#     indices = np.random.choice(image.size // 3, size=num_pixels, replace=False)
#     # Преобразуем плоские индексы в координаты (y, x)
#     idx = np.unravel_index(indices, image.shape[:-1])
#
#     # Генерируем случайные цвета для каждого пикселя: (num_pixels, 3)
#     colors = np.random.randint(0, 256, size=(num_pixels, 3))
#
#     # Присваиваем цвета по координатам
#     out[idx] = colors
#
#     return out
#
#
# def quantize_image(image: numpy.ndarray, prob: float=0.5) -> numpy.ndarray:
#     if prob <= 10:
#         factor = (prob * 10) // 5
#     else:
#         factor = 100 // 5
#     quantized_image = np.floor_divide(image, factor) * factor
#     return quantized_image.astype(np.uint8)
#
#
# def shot_noise(image: numpy.ndarray, prob: float=0.5) -> numpy.ndarray:
#     rows, cols, _ = image.shape
#     for x in range(rows):
#         for y in range(cols):
#             if random.random() < prob:
#                 image.astype(np.float64)[x, y] += random.gauss(0, 10)
#     return image.clip(0, 255).astype(np.uint8)
