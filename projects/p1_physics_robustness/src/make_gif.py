"""학습한 정책의 주행 GIF를 만든다 (S0의 따라가는 카메라, 평균 행동).

M1: 기본 물리. 저장: results/m1_baseline/gifs/<설정 이름>_seed<시드>.gif
M2: --friction, --mass로 물리 값을 바꿔 찍는다 (physics.py). 파일 이름에 배율이 붙는다:
    results/<results-dir>/gifs/<설정 이름>_seed<시드>_f<마찰>_m<질량>.gif
"""
import argparse
import math
from pathlib import Path

import imageio
from stable_baselines3 import PPO

from common import M1_CONFIGS, P1_DIR, load_config, make_vec_env, run_dir
from evaluate import wrap_angle
from physics import apply_physics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=M1_CONFIGS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--steps", type=int, help="생략하면 설정 파일의 gif.steps")
    parser.add_argument("--runs-dir")
    parser.add_argument("--results-dir", default=str(P1_DIR / "results" / "m1_baseline"))
    parser.add_argument("--friction", type=float, default=1.0, help="마찰 배율 (M2)")
    parser.add_argument("--mass", type=float, default=1.0, help="질량 배율 (M2, 관성 모멘트도 함께)")
    args = parser.parse_args()

    out_dir = Path(args.results_dir) / "gifs"
    out_dir.mkdir(parents=True, exist_ok=True)
    changed = args.friction != 1.0 or args.mass != 1.0
    for path in args.configs:
        cfg = load_config(path)
        steps = args.steps or cfg["gif"]["steps"]
        for seed in args.seeds or cfg["seeds"]:
            d = run_dir(cfg, seed, args.runs_dir)
            stats = d / "vecnormalize.pkl" if cfg.get("normalize") else None
            env = make_vec_env(cfg, seed + 3000, training=False, stats_path=stats, render_size=cfg["gif"]["size"])
            if changed:
                apply_physics(env, friction_scale=args.friction, mass_scale=args.mass)
            model = PPO.load(d / "model", device="cpu")
            obs = env.reset()
            frames, flipped, infos = [], 0, None
            for _ in range(steps):
                frames.append(env.envs[0].render())
                raw_obs = env.get_original_obs() if cfg.get("normalize") else obs
                flipped += abs(wrap_angle(float(raw_obs[0][1]))) > math.pi / 2
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, infos = env.step(action)
            env.close()
            suffix = f"_f{args.friction:g}_m{args.mass:g}" if changed else ""
            gif_path = out_dir / f"{cfg['name']}_seed{seed}{suffix}.gif"
            imageio.mimsave(gif_path, frames, duration=50, loop=0)   # 50ms = 한 스텝 0.05초 → 실제 속도
            # GIF 한 편이 대표 장면인지 숫자 평가와 맞춰 보려고, 찍은 구간의 이동 거리와 뒤집힌 비율을 함께 출력한다 (M1 Q6)
            print(f"saved {gif_path} ({gif_path.stat().st_size / 2**20:.1f} MB) | {steps * 0.05:.0f}s: "
                  f"distance {infos[0]['x_position']:.1f} m, flipped {flipped / steps * 100:.0f}% of steps", flush=True)


if __name__ == "__main__":
    main()
