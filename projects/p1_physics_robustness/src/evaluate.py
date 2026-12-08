"""P1-M1: 학습한 정책을 최종 평가하고 완료 기준을 확인한다.

시드마다 에피소드 10회(1000스텝)를 평균 행동으로 실행해 다음을 잰다.
- 점수: 에피소드 보상의 합 (정규화하지 않은 원래 보상)
- 이동 거리: 에피소드가 끝날 때 몸통의 x 위치 (시작은 0 근처)
- 뒤집힘: 몸통 기울기(관측 1번, rooty)를 -π~π로 감은 값의 절댓값이 π/2보다 큰 스텝의 비율.
  한 바퀴 돌아 다시 바로 선 경우(2π)를 뒤집힘으로 세지 않으려고 감는다.
완료 기준: 평균 점수 >= success_return 이고, 뒤집힌 스텝이 절반을 넘는 에피소드가 하나도 없을 것.
실패율: 에피소드 하나하나를 같은 기준으로 봐서, 점수 < success_return 이거나 뒤집힌 에피소드의 비율.

저장: results/m1_baseline/<out-name>.csv, <out-name>.md (기본 final_eval)
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from common import M1_CONFIGS, P1_DIR, load_config, make_vec_env, run_dir


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def evaluate_run(cfg, seed, episodes, runs_dir=None, env_hook=None):
    """env_hook: 환경을 만든 직후, 첫 reset 전에 부를 함수 (M2에서 물리 값을 바꿀 때 쓴다)."""
    d = run_dir(cfg, seed, runs_dir)
    normalize = cfg.get("normalize", False)
    env = make_vec_env(cfg, seed + 2000, training=False, stats_path=d / "vecnormalize.pkl" if normalize else None)
    if env_hook is not None:
        env_hook(env)
    model = PPO.load(d / "model", device="cpu")

    returns, distances, flip_fracs = [], [], []
    obs = env.reset()
    for _ in range(episodes):
        flipped, n = 0, 0
        while True:
            raw_obs = env.get_original_obs() if normalize else obs
            flipped += abs(wrap_angle(float(raw_obs[0][1]))) > math.pi / 2
            n += 1
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = env.step(action)
            if dones[0]:
                returns.append(float(infos[0]["episode"]["r"]))   # Monitor가 기록한 원래 보상의 합
                distances.append(float(infos[0]["x_position"]))
                flip_fracs.append(flipped / n)
                break
    env.close()
    return np.array(returns), np.array(distances), np.array(flip_fracs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=M1_CONFIGS)
    parser.add_argument("--seeds", nargs="+", type=int, help="생략하면 설정 파일의 시드")
    parser.add_argument("--episodes", type=int, help="생략하면 설정 파일의 eval.final_episodes")
    parser.add_argument("--runs-dir")
    parser.add_argument("--results-dir", default=str(P1_DIR / "results" / "m1_baseline"))
    parser.add_argument("--out-name", default="final_eval", help="저장 파일 이름 (확장자 제외)")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    md = ["| 설정 | 시드 | 점수 (평균 ± 표준편차) | 이동 거리 (m) | 뒤집힌 스텝 비율 (최대) | 실패율 (에피소드) | 완료 기준 |",
          "|---|---|---|---|---|---|---|"]
    summary = []
    episodes = None

    for path in args.configs:
        cfg = load_config(path)
        episodes = args.episodes or cfg["eval"]["final_episodes"]
        seed_means = []
        for seed in args.seeds or cfg["seeds"]:
            r, dist, flip = evaluate_run(cfg, seed, episodes, args.runs_dir)
            ok = r.mean() >= cfg["success_return"] and (flip <= 0.5).all()
            fail_rate = ((r < cfg["success_return"]) | (flip > 0.5)).mean()
            seed_means.append(r.mean())
            rows.append(dict(config=cfg["name"], seed=seed, episodes=episodes, return_mean=round(r.mean(), 1),
                             return_std=round(r.std(), 1), distance_mean=round(dist.mean(), 1),
                             flip_fraction_max=round(flip.max(), 3), fail_rate=round(fail_rate, 3), success=ok))
            md.append(f"| {cfg['description']} | {seed} | {r.mean():.1f} ± {r.std():.1f} | {dist.mean():.1f} | "
                      f"{flip.max():.3f} | {fail_rate * 100:.0f}% | {'통과' if ok else '미달'} |")
            print(f"{cfg['name']} seed {seed}: return {r.mean():.1f} ± {r.std():.1f}, distance {dist.mean():.1f} m, "
                  f"flip max {flip.max():.3f}, fail rate {fail_rate:.2f} -> {'PASS' if ok else 'FAIL'}", flush=True)
        seed_means = np.array(seed_means)
        summary.append(f"- {cfg['description']}: 시드 {len(seed_means)}개 평균 {seed_means.mean():.1f} ± {seed_means.std():.1f}")

    with open(out_dir / f"{args.out_name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / f"{args.out_name}.md").write_text(
        f"# P1-M1 평가 (시드마다 에피소드 {episodes}회, 평균 행동)\n\n" + "\n".join(md) + "\n\n" + "\n".join(summary) + "\n",
        encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
