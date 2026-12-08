"""P1-M1: 학습 중 평가 기록(evaluations.npz)으로 학습 곡선을 그린다.

설정마다 시드 3개의 곡선을 평균 내고, 표준편차를 띠로 칠한다.
저장: results/m1_baseline/learning_curve.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import M1_CONFIGS, P1_DIR, load_config, run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=M1_CONFIGS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--runs-dir")
    parser.add_argument("--results-dir", default=str(P1_DIR / "results" / "m1_baseline"))
    parser.add_argument("--title", default="P1-M1: HalfCheetah-v5, SB3 PPO (mean ± std over seeds)")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    threshold = None
    for path in args.configs:
        cfg = load_config(path)
        curves, steps = [], None
        for seed in args.seeds or cfg["seeds"]:
            data = np.load(run_dir(cfg, seed, args.runs_dir) / "evaluations.npz")
            steps = data["timesteps"]
            curves.append(data["results"].mean(axis=1))   # 평가 시점마다 에피소드 5회 평균
        n = min(len(c) for c in curves)
        curves = np.array([c[:n] for c in curves])
        x = steps[:n] / 1e6
        mean, std = curves.mean(axis=0), curves.std(axis=0)
        plt.plot(x, mean, label=f"{cfg.get('plot_label', cfg['name'])} (seeds {len(curves)})")
        plt.fill_between(x, mean - std, mean + std, alpha=0.2)
        threshold = cfg["success_return"]

    if threshold is not None:
        plt.axhline(threshold, linestyle="--", color="gray", label=f"success threshold {threshold}")
    plt.xlabel("training steps (millions)")
    plt.ylabel("eval return (1000-step episode)")
    plt.title(args.title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curve.png", dpi=120)
    print(f"saved {out_dir / 'learning_curve.png'}")


if __name__ == "__main__":
    main()
