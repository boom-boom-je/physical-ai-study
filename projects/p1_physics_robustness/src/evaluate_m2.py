"""P1-M2: M1 기준 정책을 마찰 × 질량 격자에서 평가한다 (다시 학습하지 않음).

조건(마찰 배율, 질량 배율)마다 시드 3개를 각각 episodes_per_seed회 평균 행동으로 실행한다.
- 시작 상태: M1 평가와 같은 시드(정책 시드 + 2000)라서 모든 조건이 같은 시작 상태 목록으로 평가된다.
- 관측 정규화 통계: M1 학습 때 값 그대로 고정한다 (물리가 바뀌어도 정책은 예전 기준으로 본다).
- 실패: M1과 같은 기준. 점수가 success_return(1000) 미만이거나, 뒤집힌 스텝이 절반을 넘는 에피소드.
- 점수 비율: 시드마다 (그 조건의 평균 점수 / 기본 물리(1, 1)의 평균 점수)를 구한 뒤 시드 3개로 평균 ± 표준편차.
- 급락: 점수 비율의 시드 평균이 collapse_ratio(0.5) 미만인 조건.

저장: results/m2_robustness/
- by_seed.csv: 조건 × 시드마다 점수, 점수 비율, 이동 거리, 실패율
- summary.csv, summary.md: 조건마다 시드 3개의 평균 ± 표준편차, 급락 여부
- episodes.npz: 에피소드마다 점수·이동 거리·뒤집힌 스텝 비율 (원자료)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")   # 프로세스마다 CPU 스레드 1개 (여러 프로세스를 동시에 돌리므로)

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

from common import P1_DIR, load_config
from evaluate import evaluate_run
from physics import apply_physics


def _init_worker():
    import torch
    torch.set_num_threads(1)


def run_condition(policy_config, seed, friction, mass, mass_mode, episodes):
    cfg = load_config(policy_config)
    hook = partial(apply_physics, friction_scale=friction, mass_scale=mass, mass_mode=mass_mode)
    returns, distances, flips = evaluate_run(cfg, seed, episodes, env_hook=hook)
    return seed, friction, mass, returns, distances, flips


def fmt_grid(values, frictions, masses, cell):
    """질량(위가 큰 값) × 마찰 표를 마크다운으로 만든다. cell(i_f, i_m) → 칸에 쓸 문자열."""
    lines = ["| 질량 \\ 마찰 | " + " | ".join(f"{f:g}" for f in frictions) + " |",
             "|---|" + "---|" * len(frictions)]
    for i_m in reversed(range(len(masses))):
        lines.append(f"| **{masses[i_m]:g}** | " + " | ".join(cell(i_f, i_m) for i_f in range(len(frictions))) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2_robustness.yaml")
    parser.add_argument("--episodes", type=int, help="생략하면 설정 파일의 episodes_per_seed (빠른 시험용)")
    parser.add_argument("--workers", type=int, help="생략하면 설정 파일의 workers")
    parser.add_argument("--results-dir", help="생략하면 results/<설정 이름>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    policy_cfg = load_config(cfg["policy_config"])
    policy_config = str(P1_DIR / cfg["policy_config"])
    frictions, masses, seeds = cfg["friction_scales"], cfg["mass_scales"], cfg["seeds"]
    episodes = args.episodes or cfg["episodes_per_seed"]
    workers = args.workers or cfg["workers"]
    assert 1.0 in frictions and 1.0 in masses, "기준 조건(마찰 1, 질량 1)이 격자에 있어야 점수 비율을 구할 수 있다"
    out_dir = Path(args.results_dir or P1_DIR / "results" / cfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)

    shape = (len(frictions), len(masses), len(seeds), episodes)
    returns, distances, flips = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    tasks = [(seed, f, m) for f in frictions for m in masses for seed in seeds]
    print(f"{len(frictions)}×{len(masses)} conditions × {len(seeds)} seeds × {episodes} episodes "
          f"= {len(tasks) * episodes} episodes, {workers} workers", flush=True)

    start = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        futures = [pool.submit(run_condition, policy_config, seed, f, m, cfg["mass_mode"], episodes)
                   for seed, f, m in tasks]
        for k, fut in enumerate(as_completed(futures), 1):
            seed, f, m, r, dist, flip = fut.result()
            i_f, i_m, i_s = frictions.index(f), masses.index(m), seeds.index(seed)
            returns[i_f, i_m, i_s], distances[i_f, i_m, i_s], flips[i_f, i_m, i_s] = r, dist, flip
            print(f"[{k}/{len(tasks)}] friction {f:g} mass {m:g} seed {seed}: return {r.mean():.0f} "
                  f"({time.time() - start:.0f}s)", flush=True)

    success_return = policy_cfg["success_return"]
    fail = (returns < success_return) | (flips > 0.5)           # 에피소드마다 실패 여부 (M1과 같은 기준)
    seed_mean = returns.mean(axis=3)                             # (마찰, 질량, 시드)
    nominal = seed_mean[frictions.index(1.0), masses.index(1.0)]  # 시드마다 기본 물리 점수
    ratio = seed_mean / nominal                                   # 시드마다 기본 물리 대비 비율
    fail_rate = fail.mean(axis=3)
    dist_mean = distances.mean(axis=3)
    collapsed = ratio.mean(axis=2) < cfg["collapse_ratio"]

    np.savez_compressed(out_dir / "episodes.npz", returns=returns, distances=distances, flip_fractions=flips,
                        friction_scales=frictions, mass_scales=masses, seeds=seeds)

    with open(out_dir / "by_seed.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["friction_scale", "mass_scale", "seed", "episodes", "return_mean", "return_std",
                    "ratio_to_nominal", "distance_mean", "fail_rate"])
        for i_f, f in enumerate(frictions):
            for i_m, m in enumerate(masses):
                for i_s, s in enumerate(seeds):
                    r = returns[i_f, i_m, i_s]
                    w.writerow([f, m, s, episodes, round(r.mean(), 1), round(r.std(), 1),
                                round(ratio[i_f, i_m, i_s], 4), round(dist_mean[i_f, i_m, i_s], 1),
                                round(fail_rate[i_f, i_m, i_s], 4)])

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["friction_scale", "mass_scale", "return_mean", "return_std", "ratio_mean", "ratio_std",
                    "fail_rate_mean", "fail_rate_std", "distance_mean", "collapsed"])
        for i_f, f in enumerate(frictions):
            for i_m, m in enumerate(masses):
                w.writerow([f, m, round(seed_mean[i_f, i_m].mean(), 1), round(seed_mean[i_f, i_m].std(), 1),
                            round(ratio[i_f, i_m].mean(), 4), round(ratio[i_f, i_m].std(), 4),
                            round(fail_rate[i_f, i_m].mean(), 4), round(fail_rate[i_f, i_m].std(), 4),
                            round(dist_mean[i_f, i_m].mean(), 1), bool(collapsed[i_f, i_m])])

    collapsed_list = [f"마찰 {frictions[i_f]:g} · 질량 {masses[i_m]:g} ({ratio[i_f, i_m].mean() * 100:.0f}%)"
                      for i_m in range(len(masses)) for i_f in range(len(frictions)) if collapsed[i_f, i_m]]
    md = [
        f"# 견고성 평가 결과: {cfg['description']}",
        "",
        f"- 정책: `{cfg['policy_config']}` 시드 {seeds} (M1 학습 결과, 다시 학습하지 않음)",
        f"- 조건: 마찰 배율 {frictions} × 질량 배율 {masses} (질량은 관성 모멘트와 함께, `{cfg['mass_mode']}`)",
        f"- 조건마다 시드당 {episodes}회, 평균 행동. 시작 상태는 모든 조건에서 같다",
        f"- 기본 물리(1, 1) 점수: 시드 {seeds} = " + ", ".join(f"{v:.0f}" for v in nominal),
        f"- 실패: 점수 {success_return} 미만이거나 뒤집힌 스텝이 절반을 넘는 에피소드",
        f"- 급락: 시드 3개 평균 점수 비율이 {cfg['collapse_ratio'] * 100:.0f}% 미만",
        "",
        "## 점수 비율 (이 정책 자신의 기본 물리 점수 = 100%, 시드 3개 평균 ± 표준편차)",
        "",
        fmt_grid(ratio, frictions, masses,
                 lambda i_f, i_m: f"{'**' if collapsed[i_f, i_m] else ''}{ratio[i_f, i_m].mean() * 100:.0f} ± "
                                  f"{ratio[i_f, i_m].std() * 100:.0f}{'**' if collapsed[i_f, i_m] else ''}"),
        "",
        "굵은 칸: 급락 (50% 미만)",
        "",
        "## 실패율 (%, 시드 3개 평균 ± 표준편차)",
        "",
        fmt_grid(fail_rate, frictions, masses,
                 lambda i_f, i_m: f"{fail_rate[i_f, i_m].mean() * 100:.0f} ± {fail_rate[i_f, i_m].std() * 100:.0f}"),
        "",
        "## 평균 점수 (시드 3개 평균 ± 표준편차)",
        "",
        fmt_grid(seed_mean, frictions, masses,
                 lambda i_f, i_m: f"{seed_mean[i_f, i_m].mean():.0f} ± {seed_mean[i_f, i_m].std():.0f}"),
        "",
        f"## 급락한 조건 ({len(collapsed_list)}개)",
        "",
        "\n".join(f"- {c}" for c in collapsed_list) if collapsed_list else "- 없음",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"done in {time.time() - start:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
