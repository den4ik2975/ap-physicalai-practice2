"""Строит графики обучения по results/<серия>/learning.csv после summarize.py."""
import csv
from collections import defaultdict, deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_practice2 import SERIES


def main():
    curves = defaultdict(list)
    directory = Path("results") / SERIES
    with (directory / "learning.csv").open(encoding="utf-8") as records:
        for row in csv.DictReader(records):
            curves[row["run"]].append((int(row["iteration"]), float(row["mean_reward"])))

    plot_panels(curves, directory / "learning.png", [
        ("Число итераций и вес переноса куба", ["baseline", "scale_500", "box_target_40", "box_target_4"]),
        ("Награда за стартовую позу", ["baseline", "qpos_30"]),
    ])
    plot_panels(curves, directory / "comparison.png", [
        ("Длительность обучения", ["baseline", "scale_500"]),
        ("Увеличение весов награды", ["baseline", "box_target_40", "qpos_30"]),
    ], height=3.2)


def plot_panels(curves, path, panels, height=4.0):
    fig, axes = plt.subplots(1, 2, figsize=(10, height))
    for ax, (title, names) in zip(axes, panels):
        for name in names:
            window = deque(maxlen=20)
            iterations, averages = [], []
            if not curves[name]:
                raise ValueError(f"Нет данных для {name} в learning.csv")
            for iteration, value in curves[name]:
                window.append(value)
                iterations.append(iteration)
                averages.append(sum(window) / len(window))
            ax.plot(iterations, averages, label=name)
        ax.set(title=title, xlabel="Итерация PPO", ylabel="Средняя награда")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
