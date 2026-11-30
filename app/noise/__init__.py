import numpy
import numpy as np
from PIL import Image
from PIL.ImageFile import ImageFile
# from .noises import gaus_noise, salt_a_paper, color_salt_paper, quantize_image, shot_noise, pixelated
from .noises import _gaussian_blur, _salt_and_pepper, _color_salt_paper, _quantize, _scratches, _dust_and_spots, _fold_lines, _edge_damage, _color_fade
from .colors import adjust_brightness, adjust_rgb_channels, adjust_contrast, enhance_sharpness


NOISE_REGISTRY: dict[str, callable] = {
    'gaus': _gaussian_blur,
    'salt_paper': _salt_and_pepper,
    'color_salt_paper': _color_salt_paper,
    'quantize': _quantize,
    'scratches': _scratches,
    'dust_and_spots': _dust_and_spots,
    'fold_lines': _fold_lines,
    'edge_damage': _edge_damage,
    'color_fade': _color_fade,
}

class NoiseAugmenter:
    def __init__(self,
                 noise_types: list[str] | None = None,
                 prob: float = 0.5,
                 noise_params: dict[str, dict] | None = None,
                 seed: int | None = None):
        self.noise_types = noise_types or []
        self.prob = prob                      # вероятность применения КАЖДОГО фильтра
        self.noise_params = noise_params or {}  # параметры конкретных фильтров
        self.rng = np.random.default_rng(seed)

    def add_noise(self, img: Image.Image) -> tuple[Image.Image, np.ndarray | None]:
        arr = np.asarray(img).copy()
        total_mask = None

        for name in self.noise_types:
            fn = NOISE_REGISTRY.get(name)
            if fn is None:
                continue  # или raise ValueError(f'Неизвестный фильтр: {name}')
            if self.rng.random() > self.prob:
                continue
            arr, mask = fn(arr, self.rng, **self.noise_params.get(name, {}))
            if mask is not None:
                total_mask = mask if total_mask is None else np.maximum(total_mask, mask)

        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), total_mask

    def reset_rng(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

# class NoiseAugmenter(object):
#     def __init__(self, noise_types:list[str] | None, prob:float = 2):
#         self.noise_types: list[str] = noise_types
#         self.prob: float = prob
#
#     def add_noise(self, img: ImageFile):
#         cv_img = numpy.array(img)
#         noisy_img = cv_img.copy()
#         if self.noise_types is not None:
#             for noise_type in self.noise_types:
#                 match noise_type:
#                     case 'gaus':
#                         noisy_img = gaus_noise(noisy_img, self.prob)
#                     case 'salt_paper':
#                         noisy_img = salt_a_paper(noisy_img, self.prob)
#                     case 'color_salt_paper':
#                         noisy_img = color_salt_paper(noisy_img, self.prob)
#                     case 'quantize':
#                         noisy_img = quantize_image(noisy_img, self.prob)
#                     case 'shot_noise':
#                         noisy_img = shot_noise(noisy_img, self.prob)
#                     case 'pixelated':
#                         noisy_img = pixelated(noisy_img, self.prob)
#                     case 'add_color':
#                         noisy_img = adjust_brightness(noisy_img)
#                         noisy_img = adjust_rgb_channels(noisy_img)
#                         noisy_img = adjust_contrast(noisy_img)
#                     case _:
#                         ...
#         return Image.fromarray(noisy_img)
