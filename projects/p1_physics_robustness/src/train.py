"""P1-M1: 설정 파일 하나와 시드 하나로 SB3 PPO를 학습한다.

실행 (저장소 루트에서):
  .venv\\Scripts\\python.exe projects\\p1_physics_robustness\\src\\train.py --config configs/m1_sb3_default.yaml --seed 0
저장: runs/<설정 이름>/seed_<시드>/ 에 model.zip, vecnormalize.pkl, evaluations.npz (커밋하지 않음)
"""
import argparse
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from common import load_config, make_vec_env, ppo_kwargs, run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, help="시험용: 설정 파일의 total_timesteps 대신 쓸 값")
    parser.add_argument("--eval-freq", type=int, help="시험용: 설정 파일의 eval.freq 대신 쓸 값")
    parser.add_argument("--runs-dir", help="시험용: 결과를 저장할 다른 폴더")
    args = parser.parse_args()

    torch.set_num_threads(1)   # 여러 시드를 동시에 돌릴 때 CPU 코어를 나눠 쓰게 한다
    cfg = load_config(args.config)
    steps = args.timesteps or cfg["total_timesteps"]
    out = run_dir(cfg, args.seed, args.runs_dir)

    env = make_vec_env(cfg, args.seed, training=True)
    # 평가 전용 환경. 정규화 통계는 EvalCallback이 평가할 때마다 학습 환경에서 복사해 온다.
    eval_env = make_vec_env(cfg, args.seed + 1000, training=False)

    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **ppo_kwargs(cfg))
    callback = EvalCallback(
        eval_env,
        eval_freq=args.eval_freq or cfg["eval"]["freq"],
        n_eval_episodes=cfg["eval"]["episodes"],
        deterministic=True,          # 평가 때는 무작위 없이 평균 행동
        log_path=str(out),           # evaluations.npz: 평가 시점(스텝)과 점수 → 학습 곡선
        verbose=0,
    )

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=callback)
    minutes = (time.time() - t0) / 60

    model.save(out / "model")
    if cfg.get("normalize"):
        env.save(str(out / "vecnormalize.pkl"))   # 정규화 통계도 정책의 일부라 함께 저장
    print(f"[{cfg['name']} seed {args.seed}] {steps:,} steps, {minutes:.1f} min "
          f"({steps / (minutes * 60):.0f} steps/s), last eval {callback.last_mean_reward:.1f}", flush=True)


if __name__ == "__main__":
    main()
