"""P1-M1 전체 실행: 설정 2개 × 시드 3개를 동시에 학습한 뒤 평가, 학습 곡선, GIF까지 만든다.

실행 (저장소 루트에서):
  .venv\\Scripts\\python.exe projects\\p1_physics_robustness\\src\\run_m1.py
학습 로그: runs/<설정 이름>/seed_<시드>/train.log
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from common import M1_CONFIGS, P1_DIR, load_config, run_dir

SRC = Path(__file__).resolve().parent


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
    jobs = []
    for path in M1_CONFIGS:
        cfg = load_config(path)
        for seed in cfg["seeds"]:
            log = open(run_dir(cfg, seed) / "train.log", "w", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(SRC / "train.py"), "--config", path, "--seed", str(seed)],
                                    cwd=P1_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
            jobs.append((cfg["name"], seed, proc, log))
    print(f"started {len(jobs)} training runs", flush=True)

    t0 = time.time()
    failed = []
    for name, seed, proc, log in jobs:
        code = proc.wait()
        log.close()
        print(f"[{(time.time() - t0) / 60:.0f} min] {name} seed {seed} finished (exit {code})", flush=True)
        if code != 0:
            failed.append((name, seed))
    if failed:
        print(f"failed runs: {failed} - see runs/<name>/seed_<seed>/train.log", flush=True)
        sys.exit(1)

    for script in ("evaluate.py", "plot_curves.py", "make_gif.py"):
        subprocess.run([sys.executable, str(SRC / script)], cwd=P1_DIR, env=env, check=True)
    print(f"all done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
