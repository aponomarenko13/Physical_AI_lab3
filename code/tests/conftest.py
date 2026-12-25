"""Если torchcodec не установлен, видео в тестах читается через pyav.
Если установлен, ничего не меняется.
"""
import importlib.util

if importlib.util.find_spec("torchcodec") is None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    _original_init = LeRobotDataset.__init__

    def _init_with_pyav(self, *args, **kwargs):
        if kwargs.get("video_backend") == "torchcodec":
            kwargs["video_backend"] = "pyav"
        _original_init(self, *args, **kwargs)

    LeRobotDataset.__init__ = _init_with_pyav
