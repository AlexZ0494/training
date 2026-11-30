import datetime
import time
import math

import numpy as np
import torch
import os
from torch.utils.data import random_split, DataLoader
from torchvision import transforms
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_skimage

from app.config import device, lcolumn, model_dir, lr_dir, hr_dir, checkpoin_dir, lv_dir, hv_dir
from app.models.dataset import SRDataset
from app.noise import NoiseAugmenter
from app.utils.consolegui import print_center

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


class TrainModel:
    def __init__(self, model, criterion, optimizer, batch_size: int = 120, best_psnr: float = 0.0):
        self.model = model.to(device)
        self.batch_size = batch_size
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.epoch: int = 1
        self.best_psnr: float = best_psnr
        self.version: float = 0.1
        self.total_ssim: float = 0.0
        self.avg_ssim: float = 0.0
        self.check_count: int = 0
        self.noises: list[str] = ['gaus', 'color_salt_paper', 'scratches', 'edge_damage', 'color_fade', 'fold_lines']
        self.noise_params: dict[str, dict[str, float]] = {'gaus': {'strength': 10}, 'color_salt_paper': {'amount': 0.08},
                          'scratches': {'max_len_frac': 3.8}, 'edge_damage': {'torn_max': 6},
                          'fold_lines': {'max_count': 10}}
        self.noises_test: list[str] = list()

    def validate_model(self, save_check: bool = False, exit_training: bool = False) -> None:
        start_dt: datetime = datetime.datetime.now()
        title = (
            "Checkpoint" if not save_check and not exit_training
            else "Validate Checkpoint" if not exit_training
            else "Exit Training"
        )
        print_center(title)

        self.model.eval()
        torch.cuda.empty_cache()

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        noise_augmenter = NoiseAugmenter(self.noises_test, prob=0.16)
        val_dataset = SRDataset(
            lv_dir,
            hv_dir,
            transform=transform,
            cnt_im_start=300,
            noise_augmenter=noise_augmenter,
            val_crop=256,
            return_mask=False,  # маска в валидации не нужна, если лосс её не использует
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=3,
            shuffle=False
        )

        total_psnr: float = 0.0
        total_ssim: float = 0.0
        count: int = 0

        pbar = tqdm(
            val_loader,
            unit='obj',
            ncols=lcolumn,
            ascii=True,
            bar_format='{n}/{total} {l_bar}{bar}| {elapsed}/{remaining} |{rate_noinv_fmt}',
            desc='| AVG PSNR: --.---- | AVG SSIM: --.----'
        )

        with torch.inference_mode():
            for batch in pbar:
                lr_imgs = batch['lr'].to(device)
                hr_imgs = batch['hr'].to(device)

                try:
                    outputs = self.model(lr_imgs)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    lr_c = lr_imgs[:, :, :lr_imgs.shape[-2] // 16 * 16, :lr_imgs.shape[-1] // 16 * 16]
                    outputs = self.model(lr_c)
                    outputs = outputs[:, :, :lr_imgs.shape[-2], :lr_imgs.shape[-1]]
                    hr_imgs = hr_imgs[:, :, :lr_imgs.shape[-2], :lr_imgs.shape[-1]]

                outputs_np = outputs.float().detach().cpu().numpy()   # (B, C, H, W)
                hr_np = hr_imgs.float().detach().cpu().numpy()

                outputs_np = np.transpose(outputs_np, (0, 2, 3, 1))   # (B, H, W, C)
                hr_np = np.transpose(hr_np, (0, 2, 3, 1))

                for i in range(outputs_np.shape[0]):
                    ssim_val = ssim_skimage(
                        outputs_np[i],        # i-е изображение, а не весь батч
                        hr_np[i],
                        channel_axis=-1,
                        data_range=2.0,
                        win_size=7,
                    )
                    total_ssim += ssim_val

                    mse = torch.mean((outputs - hr_imgs) ** 2).item()
                    total_psnr += 20 * math.log10(1.0 / math.sqrt(mse)) if mse > 0 else 100.0
                    count += 1

                pbar.set_description(
                    f'| AVG PSNR: {total_psnr / max(count, 1):.4f} | AVG SSIM: {total_ssim / max(count, 1):.4f}'
                )

                del lr_imgs, hr_imgs, outputs
                torch.cuda.empty_cache()

        avg_psnr = total_psnr / max(count, 1)
        avg_ssim = total_ssim / max(count, 1)

        time_spent = datetime.datetime.now() - start_dt
        print("-" * lcolumn)
        print(f"Average PSNR: {avg_psnr:.4f}")
        print(f"Best PSNR: {self.best_psnr:.4f}")
        print(f"Average SSIM: {avg_ssim:.2f}")
        print(f"Best SSIM: {self.avg_ssim:.2f}")
        print(f"Time spent on validation: {time.strftime('%H:%M:%S', time.gmtime(time_spent.seconds))}")
        print("-" * lcolumn)
        print("*" * lcolumn)

        if avg_psnr > self.best_psnr or avg_ssim > self.avg_ssim:
            self.best_psnr = avg_psnr
            self.avg_ssim = avg_ssim
            torch.save(self.model.state_dict(),
                       f'{checkpoin_dir}/checkpoint_{self.best_psnr:.4f}.pth')

        if self.best_psnr > 30.0 or self.avg_ssim > 0.9:
            if len(self.noises) > len(self.noises_test):
                self.noises_test.append(self.noises[len(self.noises_test)])
            self.check_count += 1
            torch.save(
                self.model.state_dict(),
                f'{model_dir}/QualityLifter-v{self.version:.2f}_avgpsnr{self.best_psnr:.4f}_avgssim{self.avg_ssim:.2f}.pth'
            )
            self.version += 0.1

        if exit_training:
            torch.save(self.model.state_dict(),
                       f'{checkpoin_dir}/checkpoint_{self.best_psnr:.4f}.pth')

        pbar.close()
        torch.cuda.empty_cache()
        self.model.train()

    def train_model(self):
        self.model.train()
        running_loss: float = 0
        # --- Трансформации (ToTensor + Normalize) ---
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

        noise_augmenter = NoiseAugmenter(
            noise_types=self.noises,
            prob=12,
            noise_params=self.noise_params,
        )

        dataset = SRDataset(
            lr_dir,
            hr_dir,
            cnt_im_start=14_000,
            cnt_im_end=10_000,
            val_crop=256,
            transform=transform,
            noise_augmenter=noise_augmenter,
            return_mask=False,
            cache_images=False
        )

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=2,
            persistent_workers=True,
            pin_memory = True,
            prefetch_factor = 2
        )

        # --- Красивый вывод используемых шумов и параметров ---
        print_center("Add noise for model")
        if not self.noises or len(self.noises) == 0:
            print("No noises applied.")
        else:
            print("Active noise types:")
            for i, noise_type in enumerate(self.noises, start=1):
                params = self.noise_params.get(noise_type, {})
                param_str = ", ".join(f"{k}={v}" for k, v in params.items())
                print(f"  {i}. {noise_type} ({param_str})")

        if self.best_psnr > 0:
            self.validate_model(save_check=True)
        print(f"max check Best PSNR: {self.best_psnr:.4f}")
        print_center("START Training")
        scaler = torch.amp.GradScaler('cuda')
        try:
            while self.best_psnr <= 30.0 and self.avg_ssim <=0.9 and self.check_count <= 10:
                pbar = tqdm(
                    dataloader,
                    unit='batch',
                    ncols=lcolumn,
                    ascii=True,
                    bar_format='{n}/{total} {l_bar}{bar}| {elapsed}/{remaining} |{rate_noinv_fmt}',
                    desc=f'| Epoch {self.epoch} | Loss {running_loss / len(dataloader.dataset):.2f}',
                    postfix=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                )
                day_now = datetime.datetime.now()
                print(f' {day_now.strftime('%Y-%m-%d %H:%M:%S')} '.center(lcolumn, '-'))

                for batch in pbar:
                    # --- Обработка разных форматов батча ---
                    if isinstance(batch, dict):
                        lr_imgs = batch['lr']
                        hr_imgs = batch['hr']
                        # mask = batch.get('mask')  # если нужен mask для лосса
                    else:
                        # Если датасет возвращает кортеж (lr, hr) или (lr, hr, mask)
                        if isinstance(batch, (tuple, list)):
                            if len(batch) >= 2:
                                lr_imgs, hr_imgs = batch[0], batch[1]
                            else:
                                raise ValueError("Unexpected batch format")
                        else:
                            raise ValueError("Unexpected batch type")

                    # Проверка смены дня (для логов)
                    current_time = datetime.datetime.now()
                    if day_now.day < current_time.day:
                        day_now = current_time
                        print()
                        print(f"{day_now.strftime('%Y-%m-%d %H:%M:%S')}".center(lcolumn, "-"))

                    self.optimizer.zero_grad()
                    try:
                        with torch.amp.autocast('cuda'):
                            outputs = self.model(lr_imgs.to(device, non_blocking=True))
                            loss = self.criterion(outputs, hr_imgs.to(device, non_blocking=True))

                        scaler.scale(loss).backward()
                        scaler.step(self.optimizer)
                        scaler.update()

                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        self.optimizer.zero_grad(set_to_none=True)
                        continue

                    running_loss += loss.item() * lr_imgs.size(0)
                    avg_loss = running_loss / max(len(dataset), 1)

                    pbar.set_description(
                        f"| Epoch {self.epoch} | Loss {avg_loss:.4f}"
                    )

                    del lr_imgs, hr_imgs, loss, batch

                # Конец эпохи: сброс счётчиков, валидация, инкремент
                avg_loss_epoch = running_loss / max(len(dataset), 1)
                print(f"\nEpoch {self.epoch} finished. Average Loss: {avg_loss_epoch:.4f}")

                if self.epoch != 1 and self.epoch % 10 == 0:
                    self.validate_model()
                self.epoch += 1
                running_loss = 0.0  # сброс для следующей эпохи
                torch.cuda.empty_cache()

        except KeyboardInterrupt:
            self.validate_model(exit_training=True)
            torch.save(self.model.state_dict(), f'{checkpoin_dir}/checkpoint_{self.best_psnr:.4f}.pth')

        print("-" * lcolumn, end='\n\n')
        print_center("END Training")
