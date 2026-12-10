"""P1-M3: 도메인 랜덤화(DR) 정책과 M1 정책을 같은 49개 조건에서 비교한다.

입력: results/m2_robustness/episodes.npz (M1 정책, M2 평가), results/<M3 평가 이름>/episodes.npz (DR 정책)
- 점수 기준: 두 정책 모두 M1 정책의 기본 물리 점수(시드 3개 평균)를 100%로 둔다.
  그래야 DR 때문에 기본 물리 성능이 떨어졌는지(견고성의 대가)도 보인다.
- 칸마다 시드 3개의 평균 ± 표준편차. 차이 = DR 평균 - M1 평균 (%p).
- 이김·짐·비김: 차이가 +win_margin 이상이면 이김, -win_margin 이하면 짐, 그 사이는 비김 (결과를 보기 전에 정함).
- 영역: 학습 범위 안(마찰·질량 모두 DR 범위 안) / 범위 밖 중 마찰만 벗어남 / 질량이 벗어남 / 기본 물리.
- 실패: M1과 같은 기준 (점수 1000 미만이거나 뒤집힌 스텝이 절반을 넘는 에피소드).

저장: results/<M3 평가 이름>/
- comparison.md, comparison.csv: 영역별 요약, 칸마다 두 정책의 점수·실패율·차이·판정
- dr_heatmap.png: DR 정책의 점수(M1 기본 = 100%)와 실패율. 점선 사각형이 학습 범위
- difference.png: 차이(DR - M1) 히트맵. 파랑은 DR이 나음, 빨강은 M1이 나음
- side_by_side.png: 두 정책의 점수 히트맵을 같은 기준·같은 색 범위로 나란히 (P1 보고서의 대표 그림)
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import P1_DIR, load_config
from plot_m2 import BLUE, BOUNDARY, INK, INK2, ORANGE, SURFACE, draw, draw_box, text_color

# 빨강(M1이 나음) - 회색(비슷함) - 파랑(DR이 나음). 두 팔의 밝기가 대칭이 되도록 골랐다.
DIVERGING = ["#6e1d1d", "#a52f2f", "#cf4443", "#ec8786", "#f6c3c1", "#f0efec",
             "#b7d3f6", "#6da7ec", "#2a78d6", "#1c5cab", "#0d366b"]


def load(result_dir):
    d = np.load(Path(result_dir) / "episodes.npz")
    return (d["returns"], d["flip_fractions"],
            [float(x) for x in d["friction_scales"]], [float(x) for x in d["mass_scales"]])


def in_range(values, bounds):
    lo, hi = bounds
    return np.array([lo - 1e-9 <= v <= hi + 1e-9 for v in values])


def grid_md(frictions, masses, cell):
    lines = ["| 질량 \\ 마찰 | " + " | ".join(f"{f:g}" for f in frictions) + " |",
             "|---|" + "---|" * len(frictions)]
    for i_m in reversed(range(len(masses))):
        lines.append(f"| **{masses[i_m]:g}** | " + " | ".join(cell(i_f, i_m) for i_f in range(len(frictions))) + " |")
    return "\n".join(lines)


def style_axes(ax, frictions, masses):
    ax.set_xticks(np.arange(len(frictions)) + 0.5, [f"{f:g}" for f in frictions])
    ax.set_yticks(np.arange(len(masses)) + 0.5, [f"{m:g}" for m in masses])
    ax.set_xlabel("friction scale (base friction 0.4)", color=INK2)
    ax.set_ylabel("mass scale (base 14 kg)", color=INK2)
    ax.tick_params(length=0, colors=INK2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m3_eval.yaml")
    parser.add_argument("--results-dir", help="생략하면 results/<설정 이름> (DR 평가 결과가 있는 곳, 저장도 여기에)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dr_cfg, ref_cfg = load_config(cfg["policy_config"]), load_config(cfg["reference_config"])
    out_dir = Path(args.results_dir or P1_DIR / "results" / cfg["name"])
    R1, F1, fr, ms = load(P1_DIR / cfg["reference_results"])
    R2, F2, fr2, ms2 = load(out_dir)
    assert fr == fr2 and ms == ms2, "두 평가의 격자가 같아야 한다"
    i_f1, i_m1 = fr.index(1.0), ms.index(1.0)

    ref = R1[i_f1, i_m1].mean(axis=-1).mean()                   # M1 기본 물리 점수 (시드 3개 평균) = 100%
    success = ref_cfg["success_return"]
    s1, s2 = R1.mean(axis=3) / ref * 100, R2.mean(axis=3) / ref * 100            # (마찰, 질량, 시드)
    f1 = ((R1 < success) | (F1 > 0.5)).mean(axis=3).mean(axis=2) * 100           # (마찰, 질량)
    f2 = ((R2 < success) | (F2 > 0.5)).mean(axis=3).mean(axis=2) * 100
    m1, sd1, m2, sd2 = s1.mean(2), s1.std(2), s2.mean(2), s2.std(2)
    diff = m2 - m1
    margin = cfg["win_margin"]
    outcome = np.where(diff >= margin, 1, np.where(diff <= -margin, -1, 0))   # 1 이김, 0 비김, -1 짐

    dr = dr_cfg["domain_randomization"]
    fric_in = in_range(fr, dr["friction"])[:, None]
    mass_in = in_range(ms, dr["mass"])[None, :]
    inside = fric_in & mass_in
    nominal = np.zeros_like(inside)
    nominal[i_f1, i_m1] = True
    regions = [("학습 범위 안", inside),
               ("범위 밖: 마찰만 벗어남", ~fric_in & mass_in),
               ("범위 밖: 질량이 벗어남", np.broadcast_to(~mass_in, inside.shape)),
               ("범위 밖 전체", ~inside),
               ("기본 물리 (1, 1)", nominal)]
    mark = {1: "▲", 0: "=", -1: "▼"}
    label = {1: "win", 0: "tie", -1: "lose"}

    def region_of(i_f, i_m):
        if inside[i_f, i_m]:
            return "inside"
        return "outside_friction" if mass_in[0, i_m] else "outside_mass"

    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["friction_scale", "mass_scale", "region", "m1_score_pct", "m1_score_std", "dr_score_pct",
                    "dr_score_std", "diff_pctp", "outcome", "m1_fail_pct", "dr_fail_pct"])
        for i_f, f in enumerate(fr):
            for i_m, m in enumerate(ms):
                w.writerow([f, m, region_of(i_f, i_m), round(m1[i_f, i_m], 1), round(sd1[i_f, i_m], 1),
                            round(m2[i_f, i_m], 1), round(sd2[i_f, i_m], 1), round(diff[i_f, i_m], 1),
                            label[int(outcome[i_f, i_m])], round(f1[i_f, i_m], 1), round(f2[i_f, i_m], 1)])

    summary = ["| 영역 | 칸 수 | M1 점수 (%) | DR 점수 (%) | 차이 (%p) | M1 실패율 (%) | DR 실패율 (%) | DR 이김 / 비김 / 짐 |",
               "|---|---|---|---|---|---|---|---|"]
    for name, mask in regions:
        n = int(mask.sum())
        wins, ties, losses = (int(((outcome == k) & mask).sum()) for k in (1, 0, -1))
        summary.append(f"| {name} | {n} | {m1[mask].mean():.0f} | {m2[mask].mean():.0f} | {diff[mask].mean():+.0f} | "
                       f"{f1[mask].mean():.0f} | {f2[mask].mean():.0f} | {wins} / {ties} / {losses} |")
        print(f"{name}: n={n}, M1 {m1[mask].mean():.0f}%, DR {m2[mask].mean():.0f}%, diff {diff[mask].mean():+.0f}%p, "
              f"fail {f1[mask].mean():.0f}% -> {f2[mask].mean():.0f}%, win/tie/lose {wins}/{ties}/{losses}", flush=True)

    md = [
        "# P1-M3 비교: 도메인 랜덤화 정책 vs M1 정책",
        "",
        f"- DR 정책: `{cfg['policy_config']}` (마찰 {dr['friction'][0]:g}~{dr['friction'][1]:g}배, "
        f"질량 {dr['mass'][0]:g}~{dr['mass'][1]:g}배에서 학습), M1 정책: `{cfg['reference_config']}`",
        f"- 평가: 두 정책 모두 같은 49개 조건, 시드 3개 × {R2.shape[3]}회, 같은 시작 상태",
        f"- 점수: 두 정책 모두 M1 정책의 기본 물리 점수({ref:.0f}) = 100%. 칸마다 시드 3개 평균",
        f"- 판정: 차이가 +{margin}%p 이상이면 DR 이김(▲), -{margin}%p 이하면 짐(▼), 그 사이는 비김(=)",
        "- 실패: 점수 1000 미만이거나 뒤집힌 에피소드 (M1과 같은 기준)",
        "",
        "## 영역별 요약",
        "",
        "\n".join(summary),
        "",
        "영역 안 칸들의 평균이다. 범위 밖 전체 = 마찰만 벗어남 + 질량이 벗어남.",
        "",
        "## 차이 (DR - M1, %p)와 판정",
        "",
        grid_md(fr, ms, lambda i_f, i_m: f"{diff[i_f, i_m]:+.0f} {mark[int(outcome[i_f, i_m])]}"),
        "",
        "## DR 정책 점수 (M1 기본 물리 = 100%, 시드 3개 평균 ± 표준편차)",
        "",
        grid_md(fr, ms, lambda i_f, i_m: f"{m2[i_f, i_m]:.0f} ± {sd2[i_f, i_m]:.0f}"),
        "",
        "## M1 정책 점수 (같은 기준, M2 결과)",
        "",
        grid_md(fr, ms, lambda i_f, i_m: f"{m1[i_f, i_m]:.0f} ± {sd1[i_f, i_m]:.0f}"),
        "",
        "## 실패율 (%, M1 → DR)",
        "",
        grid_md(fr, ms, lambda i_f, i_m: f"{f1[i_f, i_m]:.0f} → {f2[i_f, i_m]:.0f}"),
        "",
    ]
    (out_dir / "comparison.md").write_text("\n".join(md), encoding="utf-8")

    # 그림 공통: 배열을 (질량, 마찰)로 돌려 그린다. 학습 범위 사각형의 칸 번호
    fi = np.flatnonzero(fric_in[:, 0])
    mi = np.flatnonzero(mass_in[0])
    box = (fi[0], mi[0], fi[-1], mi[-1])
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    range_label = (f"training range (friction {dr['friction'][0]:g}-{dr['friction'][1]:g}, "
                   f"mass {dr['mass'][0]:g}-{dr['mass'][1]:g})")

    # ① DR 정책 히트맵 (점수, 실패율)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
    vmax = max(100.0, np.ceil(max(m1.max(), m2.max()) / 10) * 10)
    collapsed = (m2 < cfg["collapse_ratio"] * 100).T
    draw(fig, axes[0], m2.T, fr, ms, LinearSegmentedColormap.from_list("blue", BLUE), vmax, collapsed, None,
         "Score (% of M1 base-physics score)", "score (% of M1 base physics)", box=box)
    draw(fig, axes[1], f2.T, fr, ms, LinearSegmentedColormap.from_list("orange", ORANGE), 100.0, collapsed, None,
         "Failure rate (%)", "failed episodes (%)", box=box)
    fig.suptitle("P1-M3: domain-randomization policy (3 seeds x 100 episodes)", color=INK, fontsize=13,
                 x=0.02, ha="left")
    handles = [Line2D([0], [0], label=f"collapse boundary (score {cfg['collapse_ratio'] * 100:.0f}% of M1 base)",
                      **BOUNDARY),
               Patch(facecolor="none", edgecolor=INK2, linewidth=1.8, linestyle="--", label=range_label)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=2, frameon=False,
               labelcolor=INK2, handlelength=2.4)
    fig.text(0.02, 0.012, "Same grid, start states and episode count as M2. Each cell: mean of 3 seeds; "
             "std in comparison.md", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(out_dir / "dr_heatmap.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # ② 차이 히트맵 (DR - M1)
    lim = max(margin * 2, np.ceil(np.abs(diff).max() / 10) * 10)
    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, ax = plt.subplots(figsize=(7.6, 6.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    values = diff.T
    mesh = ax.pcolormesh(np.arange(len(fr) + 1), np.arange(len(ms) + 1), values, cmap=cmap, norm=norm,
                         edgecolors=SURFACE, linewidth=2)
    for i_m in range(len(ms)):
        for i_f in range(len(fr)):
            v = values[i_m, i_f]
            decided = abs(v) >= margin
            ax.text(i_f + 0.5, i_m + 0.5, f"{v:+.0f}", ha="center", va="center", fontsize=9,
                    fontweight="bold" if decided else "normal",
                    color=text_color(cmap(norm(v))[:3]) if decided else INK2)
    draw_box(ax, *box)
    style_axes(ax, fr, ms)
    ax.set_title("DR minus M1 (percentage points of M1 base score)", color=INK, fontsize=11, loc="left")
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, colors=INK2)
    cbar.set_label("DR better (blue)  /  M1 better (red)", color=INK2)
    fig.text(0.02, 0.012, f"bold: |difference| >= {margin} %p (counted as win or loss); "
             f"dashed box: {range_label}", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_dir / "difference.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # ③ 나란히: 두 정책의 점수 (같은 기준, 같은 색 범위). 점선은 각 정책이 학습할 때 겪은 물리
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
    blue = LinearSegmentedColormap.from_list("blue", BLUE)
    draw(fig, axes[0], m1.T, fr, ms, blue, vmax, (m1 < cfg["collapse_ratio"] * 100).T, (i_m1, i_f1),
         "M1: trained on base physics only", "score (% of M1 base physics)")
    draw(fig, axes[1], m2.T, fr, ms, blue, vmax, collapsed, None,
         "DR: friction and mass randomized in training", "score (% of M1 base physics)", box=box)
    fig.suptitle("P1: score under changed friction and mass, before and after domain randomization",
                 color=INK, fontsize=13, x=0.02, ha="left")
    handles = [Line2D([0], [0], label=f"collapse boundary (score {cfg['collapse_ratio'] * 100:.0f}% of M1 base)",
                      **BOUNDARY),
               Patch(facecolor="none", edgecolor=INK2, linewidth=1.8, linestyle="--",
                     label="physics seen in training")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=2, frameon=False,
               labelcolor=INK2, handlelength=2.4)
    fig.text(0.02, 0.012, "HalfCheetah-v5, SB3 PPO. Each cell: mean of 3 seeds x 100 episodes, same start states. "
             "100% = M1 score on base physics", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(out_dir / "side_by_side.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(f"saved comparison.md/csv, dr_heatmap.png, difference.png, side_by_side.png -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
