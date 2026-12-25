"""Просмотр эпизода: кадры с камеры, действия и график команд.

Запуск: python3 visualize_episode.py --episode dataset/demo/episode_0000.npz
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_episode(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def print_summary(ep):
    for name, array in ep.items():
        print(f"{name:8s} shape={array.shape} dtype={array.dtype}")
    print("Эпизод успешный" if ep["success"] == 1 else "Эпизод неуспешный")


def pick_steps(length, count):
    """Равномерно выбрать шаги от первого до последнего."""
    return np.unique(np.linspace(0, length - 1, count).astype(int))


def draw(ep, steps, out_path):
    obs, actions = ep["obs"], ep["actions"]
    fig = plt.figure(figsize=(3 * len(steps), 7))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.5, 1])

    # Верхний ряд: кадры и все 8 чисел действия под каждым
    axes = top.subplots(1, len(steps), squeeze=False)[0]
    top.subplots_adjust(bottom=0.36, top=0.92, left=0.03, right=0.97)
    for ax, t in zip(axes, steps):
        ax.imshow(obs[t])
        ax.set_title(f"t = {t}")
        ax.axis("off")
        lines = [f"a{i + 1} = {value:+.3f}" for i, value in enumerate(actions[t])]
        ax.text(0.5, -0.05, "\n".join(lines), transform=ax.transAxes,
                ha="center", va="top", fontsize=8, family="monospace")
        print(f"t={t}:", " ".join(f"{v:+.3f}" for v in actions[t]))

    # Нижний график: как команды меняются за эпизод
    ax = bottom.subplots()
    bottom.subplots_adjust(bottom=0.2, left=0.07, right=0.97)
    ax.plot(actions[:, :7], color="lightgray")
    ax.plot([], [], color="lightgray", label="суставы a1–a7")
    ax.plot(actions[:, 7], color="tab:red", linewidth=2, label="гриппер a8")
    for t in steps:
        ax.axvline(t, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel("шаг")
    ax.set_ylabel("команда")
    ax.legend(loc="lower left")

    fig.savefig(out_path, dpi=140)
    print("Картинка:", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", default="dataset/demo/episode_0000.npz")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--out", default="episode_frames.png")
    args = parser.parse_args()

    episode = load_episode(args.episode)
    print_summary(episode)
    draw(episode, pick_steps(len(episode["obs"]), args.frames), args.out)
