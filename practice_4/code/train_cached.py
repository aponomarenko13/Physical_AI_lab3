"""Запуск train_bc.py с кадрами в оперативной памяти.

Обычный загрузчик на каждой эпохе заново декодирует видео, это долго. Здесь все кадры читаются один раз тем же
загрузчиком, а обучение, данные и параметры остаются теми же.
Аргументы такие же, как у train_bc.py.
"""
import time

import torch
from torch.utils.data import DataLoader, Dataset

import train_bc

OriginalDataset = train_bc.EpisodeDataset


class CachedDataset(Dataset):
    def __init__(self, data_dir):
        started = time.time()
        source = OriginalDataset(data_dir)
        rng_state = torch.random.get_rng_state()
        images, actions = [], []
        for obs, action in DataLoader(source, batch_size=256, num_workers=2):
            # храним как uint8: занимает в 4 раза меньше памяти
            images.append((obs * 255).round().to(torch.uint8))
            actions.append(action)
        torch.random.set_rng_state(rng_state)
        self.images = torch.cat(images)
        self.actions = torch.cat(actions)
        print(f"В памяти {len(self.images)} кадров, "
              f"{self.images.numel() / 1e6:.0f} МБ, {time.time() - started:.0f} с")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx].to(torch.float32) / 255, self.actions[idx]


if __name__ == "__main__":
    train_bc.EpisodeDataset = CachedDataset
    train_bc.main()
