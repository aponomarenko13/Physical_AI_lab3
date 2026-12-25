"""Проверка датасета через API LeRobot (Урок 4).

Запуск: python3 check_dataset.py dataset/test_5
"""
import importlib.util
import sys

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = sys.argv[1] if len(sys.argv) > 1 else "dataset/test_5"
# Если torchcodec не установлен, видео читаем через pyav
backend = "torchcodec" if importlib.util.find_spec("torchcodec") else "pyav"
dataset = LeRobotDataset(repo_id="local/practice3", root=root, video_backend=backend)

print("Датасет:       ", root)
print("total_episodes:", dataset.meta.total_episodes)
print("total_frames:  ", dataset.meta.total_frames)
print("fps:           ", dataset.meta.fps)

sample = dataset[0]
image = sample["observation.images.front"]
print("ключи:         ", list(sample.keys()))
print("изображение:   ", tuple(image.shape), image.dtype,
      f"от {float(image.min()):.2f} до {float(image.max()):.2f}")
print("действие:      ", tuple(sample["action"].shape), sample["action"].dtype)

# Гриппер в эпизоде должен быть и открыт (+1), и закрыт (-1)
gripper = np.asarray(dataset.hf_dataset.with_format("numpy")["action"][:])[:, 7]
print(f"гриппер:        открыт на {np.mean(gripper > 0):.0%} шагов, "
      f"закрыт на {np.mean(gripper < 0):.0%}")
