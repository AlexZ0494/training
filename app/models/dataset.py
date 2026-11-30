import os

import numpy as np
import torch
from PIL import Image
from PIL.ImageFile import ImageFile
from torch.utils.data import Dataset

from ..noise import NoiseAugmenter
Image.LOAD_TRUNCATED_IMAGES = True


class SRDataset(Dataset):
    def __init__(self,
                 lr_dir: str,
                 hr_dir: str,
                 cnt_im_start: int,
                 cnt_im_end: int | None = None,
                 transform=None,
                 noise_augmenter=None,
                 return_mask: bool = False,
                 cache_images: bool = False,
                 val_crop: int | None = None):
        self.lr_dir, self.hr_dir = lr_dir, hr_dir
        self.transform = transform
        self.noise_augmenter = noise_augmenter
        self.return_mask = return_mask
        self.val_crop = val_crop

        # --- проверяем, что пары действительно совпадают ---
        lr_names = sorted(os.listdir(lr_dir))
        hr_names = sorted(os.listdir(hr_dir))
        if cnt_im_end is None:
            lr_names, hr_names = lr_names[:cnt_im_start], hr_names[:cnt_im_start]
        else:
            lr_names = lr_names[:cnt_im_start] + lr_names[-cnt_im_end:]
            hr_names = hr_names[:cnt_im_start] + hr_names[-cnt_im_end:]

        lr_bases = {os.path.splitext(n)[0] for n in lr_names}
        hr_bases = {os.path.splitext(n)[0] for n in hr_names}
        mismatched = lr_bases.symmetric_difference(hr_bases)
        if mismatched:
            raise ValueError(f'Пары LR/HR не совпадают: {sorted(mismatched)[:5]} ...')

        self.lr_paths = lr_names
        self.hr_paths = hr_names

        self._cache: dict[int, tuple] = {} if cache_images else None

    def __len__(self) -> int:
        return len(self.lr_paths)

    def _seed_for(self, idx: int) -> int:
        # уникальный, но воспроизводимый seed на сэмпл;
        # пермутация по эпохе — через torch.initial_seed (меняется каждый epoch при shuffle)
        return (torch.initial_seed() + idx) % (2**31)

    def __getitem__(self, idx: int) -> dict:
        if self._cache is not None and idx in self._cache:
            lr_img, hr_img = self._cache[idx]
        else:
            lr_img = Image.open(os.path.join(self.lr_dir, self.lr_paths[idx])).convert('RGB')
            hr_img = Image.open(os.path.join(self.hr_dir, self.hr_paths[idx])).convert('RGB')
            if self._cache is not None:
                self._cache[idx] = (lr_img, hr_img)

        if self.val_crop is not None:
            scale = hr_img.width // lr_img.width
            cw = self.val_crop // scale
            x = (lr_img.width - cw) // 2
            y = (lr_img.height - cw) // 2
            lr_img = lr_img.crop((x, y, x + cw, y + cw))
            hr_img = hr_img.crop((x * scale, y * scale,
                                  (x + cw) * scale, (y + cw) * scale))

        mask = None
        if self.noise_augmenter is not None:
            # пересеиваем генератор на каждый сэмпл — воспроизводимость и разные воркеры
            self.noise_augmenter.reset_rng(self._seed_for(idx))
            lr_img, mask = self.noise_augmenter.add_noise(lr_img)

        if self.transform is not None:
            lr_img = self.transform(lr_img)
            hr_img = self.transform(hr_img)

        if self.return_mask and mask is not None:
            mask = torch.from_numpy(np.asarray(mask, dtype=np.float32) / 255.0)
            mask = mask.unsqueeze(0)  # (1, H, W)

        if self.return_mask:
            return {'lr': lr_img, 'hr': hr_img, 'mask': mask}
        return {'lr': lr_img, 'hr': hr_img}


# class SRDataset(Dataset):
#     def __init__(self, lr_dir: str, hr_dir: str, cnt_im_start: int, cnt_im_end: int | None = None, transform=None, noise_augmenter=None):
#         self.lr_dir: str = lr_dir
#         self.hr_dir: str = hr_dir
#         llr_dir: list[str] = sorted(os.listdir(lr_dir))
#         lhr_dir: list[str] = sorted(os.listdir(hr_dir))
#         if cnt_im_end is None:
#             self.lr_paths: list[str] = llr_dir[:cnt_im_start]
#             self.hr_paths: list[str]= lhr_dir[:cnt_im_start]
#         else:
#             self.lr_paths: list[str] = llr_dir[:cnt_im_start] + llr_dir[-cnt_im_end:]
#             self.hr_paths: list[str] = lhr_dir[:cnt_im_start] + lhr_dir[-cnt_im_end:]
#         self.transform = transform
#         self.noise_augmenter = noise_augmenter
#
#     def __len__(self) -> int:
#         return len(self.lr_paths)
#
#     def __getitem__(self, idx: int) -> tuple[ImageFile, ImageFile]:
#         lr_img_path = os.path.join(self.lr_dir, self.lr_paths[idx])
#         hr_img_path = os.path.join(self.hr_dir, self.hr_paths[idx])
#
#         if self.noise_augmenter is not None:
#             lr_image = self.noise_augmenter.add_noise(Image.open(lr_img_path).convert('RGB'))
#         else:
#             lr_image = Image.open(lr_img_path).convert('RGB')
#         hr_image: ImageFile = Image.open(hr_img_path).convert('RGB')
#
#         if self.transform is not None:
#             lr_image = self.transform(lr_image)
#             hr_image = self.transform(hr_image)
#         # lr_image = lr_image.unsqueeze(0)
#         # hr_image = hr_image.unsqueeze(0)
#
#         return lr_image, hr_image
