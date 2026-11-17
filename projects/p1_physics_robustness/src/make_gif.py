"""P1-M1: 학습한 정책의 주행 GIF를 만든다 (S0의 따라가는 카메라, 평균 행동).

저장: results/m1_baseline/gifs/<설정 이름>_seed<시드>.gif
"""
import argparse
from pathlib import Path

import imageio
from stable_baselines3 import PPO

from common import M1_CONFIGS, P1_DIR, load_config, make_vec_env, run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=M1_CONFIGS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int, help="생략하면 설정 파일의 gif.steps")
    parser.add_argument("--runs-dir")
    parser.add_argument("--results-dir", default=str(P1_DIR / "results" / "m1_baseline"))
    args = parser.parse_args()

    out_dir = Path(args.results_dir) / "gifs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.configs:
        cfg = load_config(path)
        steps = args.steps or cfg["gif"]["steps"]
        for seed in args.seeds or cfg["seeds"]:
            d = run_dir(cfg, seed, args.runs_dir)
            stats = d / "vecnormalize.pkl" if cfg.get("normalize") else None
            env = make_vec_env(cfg, seed + 3000, training=False, stats_path=stats, render_size=cfg["gif"]["size"])
            model = PPO.load(d / "model", device="cpu")
            obs = env.reset()
            frames = []
            for _ in range(steps):
                frames.append(env.envs[0].render())
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, _ = env.step(action)
            env.close()
            gif_path = out_dir / f"{cfg['name']}_seed{seed}.gif"
            imageio.mimsave(gif_path, frames, duration=50, loop=0)   # 50ms = 한 스텝 0.05초 → 실제 속도
            print(f"saved {gif_path} ({gif_path.stat().st_size / 2**20:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
