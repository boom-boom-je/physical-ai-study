"""P1-M3 전체 실행: 도메인 랜덤화 정책을 시드 3개로 동시에 학습한 뒤, M2와 같은 격자에서 평가하고 M1과 비교한다.

실행 (저장소 루트에서):
  .venv\\Scripts\\python.exe projects\\p1_physics_robustness\\src\\run_m3.py               # 학습 → 평가 → 비교
  .venv\\Scripts\\python.exe projects\\p1_physics_robustness\\src\\run_m3.py --steps train # 학습만
학습 로그: runs/m3_dr/seed_<시드>/train.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from common import P1_DIR, load_config, run_dir

SRC = Path(__file__).resolve().parent
TRAIN_CONFIG = "configs/m3_dr.yaml"
EVAL_CONFIG = "configs/m3_eval.yaml"
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")


def run(args):
    print("$ " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=P1_DIR, env=ENV, check=True)


def train():
    cfg = load_config(TRAIN_CONFIG)
    jobs = []
    for seed in cfg["seeds"]:
        log = open(run_dir(cfg, seed) / "train.log", "w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, str(SRC / "train.py"), "--config", TRAIN_CONFIG, "--seed", str(seed)],
                                cwd=P1_DIR, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        jobs.append((seed, proc, log))
    print(f"started {len(jobs)} training runs ({cfg['name']})", flush=True)
    t0 = time.time()
    failed = []
    for seed, proc, log in jobs:
        code = proc.wait()
        log.close()
        print(f"[{(time.time() - t0) / 60:.0f} min] {cfg['name']} seed {seed} finished (exit {code})", flush=True)
        if code != 0:
            failed.append(seed)
    if failed:
        sys.exit(f"failed seeds: {failed} - see runs/{cfg['name']}/seed_<seed>/train.log")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", nargs="+", choices=["train", "eval", "report"], default=["train", "eval", "report"])
    args = parser.parse_args()
    if "train" in args.steps:
        train()
    if "eval" in args.steps:
        run([str(SRC / "evaluate_m2.py"), "--config", EVAL_CONFIG])
    if "report" in args.steps:
        run([str(SRC / "compare_m3.py")])
        run([str(SRC / "plot_curves.py"), "--configs", "configs/m1_zoo.yaml", TRAIN_CONFIG,
             "--results-dir", str(P1_DIR / "results" / load_config(EVAL_CONFIG)["name"]),
             "--title", "P1-M3: M1 vs domain randomization, evaluated on base physics (mean ± std over seeds)"])


if __name__ == "__main__":
    main()
