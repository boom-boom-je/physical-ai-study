"""P1-M2: 견고성 평가 결과(summary.csv)로 히트맵 2장을 그린다.

① 점수 비율 (기본 물리 = 100%)  ② 실패율 (점수 1000 미만이거나 뒤집힌 에피소드의 비율)
- 칸 하나가 조건(마찰 배율 × 질량 배율) 하나이고, 값은 시드 3개의 평균이다. 표준편차는 summary.md에 있다.
- 급락한 칸(점수 비율 < collapse_ratio)과 아닌 칸 사이에 굵은 경계선을 긋는다. 학습 때의 기본 물리 칸은 점선 테두리.
- 색은 값의 크기를 나타내므로 한 가지 색의 밝기 단계를 쓴다 (진할수록 큰 값). 점수는 파랑, 실패율은 주황.
- 한글 글꼴이 그림에서 깨지므로 그림 안의 글자는 영어로 쓴다.

저장: results/m2_robustness/heatmap.png
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import P1_DIR, load_config

SURFACE, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
        "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
ORANGE = ["#fde6da", "#fbd0b9", "#f8b593", "#f39a6d", "#ee8150", "#eb6834",
          "#d4592a", "#b84b22", "#9b3e1b", "#7e3215", "#62270f"]


def luminance(rgb):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def text_color(rgb):
    """칸 색 위에서 더 잘 읽히는 글자색 (흰색과 검정 중 대비가 큰 쪽)."""
    lum = luminance(rgb)
    on_white = (1.05) / (lum + 0.05)
    on_ink = (lum + 0.05) / (luminance(to_rgb(INK)) + 0.05)
    return "#ffffff" if on_white >= on_ink else INK


def outline(ax, i_f, i_m, **kw):
    ax.add_patch(Rectangle((i_f + 0.07, i_m + 0.07), 0.86, 0.86, fill=False, **kw))


def draw_boundary(ax, mask, **kw):
    """mask가 바뀌는 칸 사이(급락한 칸과 아닌 칸 사이)에만 선을 긋는다."""
    n_m, n_f = mask.shape
    for i_m in range(n_m):
        for i_f in range(n_f):
            if i_f + 1 < n_f and mask[i_m, i_f] != mask[i_m, i_f + 1]:
                ax.plot([i_f + 1, i_f + 1], [i_m, i_m + 1], **kw)
            if i_m + 1 < n_m and mask[i_m, i_f] != mask[i_m + 1, i_f]:
                ax.plot([i_f, i_f + 1], [i_m + 1, i_m + 1], **kw)


BOUNDARY = dict(color=INK, linewidth=2.6, solid_capstyle="projecting")


def draw_box(ax, i_f0, i_m0, i_f1, i_m1, **kw):
    """칸 (i_f0, i_m0)부터 (i_f1, i_m1)까지를 감싸는 점선 사각형 (M3: 학습 범위 표시)."""
    ax.add_patch(Rectangle((i_f0 + 0.04, i_m0 + 0.04), i_f1 - i_f0 + 0.92, i_m1 - i_m0 + 0.92, fill=False,
                           edgecolor=INK2, linewidth=1.8, linestyle=(0, (4, 2)), **kw))


def draw(fig, ax, values, frictions, masses, cmap, vmax, collapsed, nominal, title, cbar_label, box=None):
    """nominal: 점선으로 표시할 기본 물리 칸 (질량 번호, 마찰 번호) 또는 None. box: draw_box에 넘길 범위 또는 None."""
    n_m, n_f = values.shape
    mesh = ax.pcolormesh(np.arange(n_f + 1), np.arange(n_m + 1), values, cmap=cmap, vmin=0, vmax=vmax,
                         edgecolors=SURFACE, linewidth=2)
    for i_m in range(n_m):
        for i_f in range(n_f):
            v = values[i_m, i_f]
            ax.text(i_f + 0.5, i_m + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color=text_color(cmap(min(v / vmax, 1.0))[:3]))
    draw_boundary(ax, collapsed, **BOUNDARY)
    if nominal is not None:
        outline(ax, nominal[1], nominal[0], edgecolor=INK2, linewidth=1.6, linestyle=(0, (3, 2)))
    if box is not None:
        draw_box(ax, *box)
    ax.set_xticks(np.arange(n_f) + 0.5, [f"{f:g}" for f in frictions])
    ax.set_yticks(np.arange(n_m) + 0.5, [f"{m:g}" for m in masses])
    ax.set_xlabel("friction scale (base friction 0.4)", color=INK2)
    ax.set_ylabel("mass scale (base 14 kg)", color=INK2)
    ax.tick_params(length=0, colors=INK2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, colors=INK2)
    cbar.set_label(cbar_label, color=INK2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m2_robustness.yaml")
    parser.add_argument("--results-dir", help="생략하면 results/<설정 이름>")
    args = parser.parse_args()

    cfg = load_config(args.config)
    frictions, masses = cfg["friction_scales"], cfg["mass_scales"]
    out_dir = Path(args.results_dir or P1_DIR / "results" / cfg["name"])
    ratio = np.zeros((len(masses), len(frictions)))
    fail = np.zeros_like(ratio)
    with open(out_dir / "summary.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            i_f, i_m = frictions.index(float(row["friction_scale"])), masses.index(float(row["mass_scale"]))
            ratio[i_m, i_f] = float(row["ratio_mean"]) * 100
            fail[i_m, i_f] = float(row["fail_rate_mean"]) * 100
    collapsed = ratio < cfg["collapse_ratio"] * 100
    nominal = (masses.index(1.0), frictions.index(1.0))

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
    vmax = max(100.0, np.ceil(ratio.max() / 10) * 10)
    draw(fig, axes[0], ratio, frictions, masses, LinearSegmentedColormap.from_list("blue", BLUE), vmax,
         collapsed, nominal, "Score vs. base physics (%)", "score (% of base physics)")
    draw(fig, axes[1], fail, frictions, masses, LinearSegmentedColormap.from_list("orange", ORANGE), 100.0,
         collapsed, nominal, "Failure rate (%)", "failed episodes (%)")
    fig.suptitle("P1-M2: M1 policy (RL Zoo, 3 seeds x 100 episodes) under changed friction and mass",
                 color=INK, fontsize=13, x=0.02, ha="left")
    handles = [Line2D([0], [0], label=f"collapse boundary (score {cfg['collapse_ratio'] * 100:.0f}% of base)",
                      **BOUNDARY),
               Patch(facecolor="none", edgecolor=INK2, linewidth=1.6, linestyle="--",
                     label="training physics (friction 1, mass 1)")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=2, frameon=False,
               labelcolor=INK2, handlelength=2.4)
    fig.text(0.02, 0.012, "failure = score < 1000 or flipped over (same as M1). "
             "Each cell: mean of 3 seeds; std in summary.md", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    out = out_dir / "heatmap.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
