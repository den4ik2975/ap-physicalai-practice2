"""Последовательный запуск 5 экспериментов из корня проекта в GPU-контейнере."""
import json
import subprocess
from pathlib import Path


SERIES = "default4096"
EXPERIMENTS = [
    ("baseline", 1001, []),
    ("scale_500", 500, []),
    ("box_target_40", 1001, ["--box_target", "40"]),
    ("qpos_30", 1001, ["--robot_target_qpos", "30"]),
    ("box_target_4", 1001, ["--box_target", "4"]),
]


def run(command, log):
    print(" ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)


def main():
    for name, iterations, flags in EXPERIMENTS:
        directory = Path("logs") / SERIES / name
        directory.mkdir(parents=True, exist_ok=True)
        complete = directory / "trained.json"
        if not complete.exists():
            cmd = ["python3", "-u", "train.py", "--exp_name", f"{SERIES}/{name}"]
            if name == "scale_500":
                cmd.extend(["--max_iters", str(iterations)])
            cmd.extend(flags)
            run(cmd, directory / "train.log")
            checkpoint = max(directory.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
            complete.write_text(json.dumps({"command": cmd, "checkpoint": checkpoint.name}))
        checkpoint = directory / json.loads(complete.read_text())["checkpoint"]
        metrics = directory / "episodes.json"
        if not metrics.exists():
            run(["python3", "-u", "inference.py", "--checkpoint", str(checkpoint),
                 "--device", "cuda:0", "--seed", "42", "--episodes", "10",
                 "--metrics_json", str(metrics)], directory / "inference.log")
        episodes = json.loads(metrics.read_text())
        print(f"{name}: {sum(ep['success'] for ep in episodes)}/10", flush=True)
    print("Все запуски завершены", flush=True)


if __name__ == "__main__":
    main()
