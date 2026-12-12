"""Собирает логи 5 запусков в CSV и сводку REPORT.md. Запускать из корня проекта."""
import csv
import json
import re
from pathlib import Path
from statistics import mean, median

from run_practice2 import EXPERIMENTS, SERIES


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def format_number(value, signed=False):
    return format(value, "+.2f" if signed else ".2f")


def experiment_table(rows, *, compare=False):
    columns = ["Эксперимент", "Изменения в коде", "Команда запуска", "mean_reward", "SR (k/10)"]
    columns += ["d mean_reward", "d SR"] if compare else ["Время"]
    columns.append("Поведение")
    alignment = ["---"] * 3 + ["---:"] * (len(columns) - 4) + ["---"]
    table = [columns, alignment]
    for r in rows:
        code = "-" if r["change"] == "-" else f"`{r['change']}`"
        row = [f"`{r['run']}`", code, f"`{r['command']}`", format_number(r["mean_reward"]),
               f"{r['delivered']}/10"]
        if compare:
            if r["run"] == "baseline":
                row += ["-", "-"]
            else:
                row += [format_number(r["delta_reward"], signed=True), f"{r['delta_delivered']}/10"]
        else:
            minutes, seconds = divmod(r["seconds"], 60)
            row.append(f"{minutes} мин {seconds:02d} с")
        if not r["lifted"]:
            row.append("Куб не поднимался со стола")
        elif r["lifted"] == r["delivered"] == 10:
            row.append("Поднял и доставил куб во всех 10 эпизодах")
        else:
            row.append(f"Поднял в {r['lifted']}/10 эпизодах, доставил в {r['delivered']}/10")
        table.append(row)
    return ["| " + " | ".join(row) + " |" for row in table]


def write_report(out, summary):
    first_four, own = summary[:4], summary[4]
    lines = [
        "# Сводка по логам Практики 2", "",
        "Основной разбор экспериментов: [README.md](../../README.md), гипотеза: [HYPOTHESIS.md](../../HYPOTHESIS.md).", "",
        "## Таблица наблюдений", "",
        "Время и `mean_reward` взяты из конца лога обучения; SR - доля из 10 эпизодов с финальным "
        f"расстоянием до цели меньше 5 см (префикс `{SERIES}/` в именах опущен).", "",
        *experiment_table(first_four), "",
        "## Сравнение 4 запусков с baseline", "",
        *experiment_table(first_four, compare=True), "",
        "## Самостоятельный эксперимент", "",
        *experiment_table([own]), "",
        f"По награде ожидание сбылось ({format_number(own['delta_reward'], True)}), а по SR нет: "
        f"у baseline {first_four[0]['delivered']}/10, у box_target_4 те же {own['delivered']}/10.", "",
        "## Оценка со штатными весами награды", "",
        "Средняя награда за эпизод в `inference.py` со стандартными весами среды (10 эпизодов, seed 42-51).", "",
        "| Запуск | Чекпоинт | Средняя награда за эпизод | Подъемы | Медиана до цели |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in summary:
        lines.append(f"| `{row['run']}` | `{row['checkpoint']}` | {format_number(row['eval_reward'])} | "
                     f"{row['lifted']}/10 | {format_number(row['median_distance_cm'])} см |")
    lines.extend(["", "![Награда по итерациям PPO](learning.png)", "",
                  "Кривые сглажены по 20 последним итерациям, вертикальные шкалы разные "
                  "(начальные итерации без завершенных эпизодов в CSV не попали).", "",
                  "Файлы: [summary.csv](summary.csv), [episodes.csv](episodes.csv), [learning.csv](learning.csv)."])
    with (out / "REPORT.md").open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main():
    summary, episodes, learning = [], [], []
    root = Path("logs") / SERIES
    for name, iterations, flags in EXPERIMENTS:
        directory = root / name
        meta = json.loads((directory / "training.json").read_text())
        done = json.loads((directory / "trained.json").read_text())
        weights = {"box_target": 8., "robot_target_qpos": .3, "gripper_box": 4., "no_floor_collision": .25}
        change = "-"
        if flags:
            parameter = flags[0].removeprefix("--")
            weights[parameter] = float(flags[1])
            change = f"env_cfg.reward_config.scales.{parameter} = {weights[parameter]}"
        text = (directory / "train.log").read_text(encoding="utf-8")
        iters = re.split(r"Learning iteration\s+(\d+)/\d+", text)
        curve = []
        for iteration, block in zip(iters[1::2], iters[2::2]):
            value = re.search(r"Mean reward:\s*([^\s]+)", block)
            if value:
                curve.append({"run": name, "iteration": int(iteration), "mean_reward": float(value[1])})
        learning.extend(curve)
        elapsed = re.search(r"Обучение завершено за (\d+) с", text)
        rollout = json.loads((directory / "episodes.json").read_text())
        for e in rollout:
            episodes.append({"run": name, **e})
        summary.append({"run": name, "checkpoint": done["checkpoint"], "iterations": iterations,
                        "num_envs": meta["num_envs"], "box_target": weights["box_target"],
                        "robot_target_qpos": weights["robot_target_qpos"],
                        "mean_reward": curve[-1]["mean_reward"], "seconds": int(elapsed[1]),
                        "eval_reward": round(mean(e["reward"] for e in rollout), 2),
                        "delivered": sum(e["success"] for e in rollout),
                        "lifted": sum(e["grasp"] for e in rollout),
                        "change": change, "command": " ".join(done["command"]),
                        "median_distance_cm": round(100 * median(e["distance_m"] for e in rollout), 2)})
    for row in summary:
        row["delta_reward"] = round(row["mean_reward"] - summary[0]["mean_reward"], 2)
        row["delta_delivered"] = row["delivered"] - summary[0]["delivered"]
    out = Path("results") / SERIES
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "episodes.csv", episodes)
    write_csv(out / "learning.csv", learning)
    write_report(out, summary)


if __name__ == "__main__":
    main()
