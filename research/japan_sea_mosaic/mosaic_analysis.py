"""日本海モザイク分析：シナリオ比較と仮説H1〜H3の検証。

使い方:
    python mosaic_analysis.py            # 標準（数分）
    python mosaic_analysis.py --quick    # 試行回数を減らした確認用

出力: results/ に CSV と PNG（図の文字は英語。CI環境に日本語フォントが無いため）
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import simulate
from params import SCENARIOS, default_params, scenario_params

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"

# 図用の英語名
EN = {
    "現状相当": "Current", "近未来": "Near future", "極限（常時観測）": "Extreme (persistent)",
    "公開SAR": "Public SAR", "商用SAR-A": "Comm. SAR-A", "商用SAR-B": "Comm. SAR-B",
    "中分解能光学": "Optical (med-res)", "高分解能光学": "Optical (hi-res)",
    "商用RF": "Comm. RF", "公開夜間光": "Public night lights",
}


def run_scenarios(n):
    rows = []
    for name in SCENARIOS:
        p = scenario_params(name)
        r = simulate(p, n_trials=n, seed=1)
        rows.append({"scenario": name, "ais_rate": p.ais_rate, "n_dark_fish": p.n_fish,
                     "n_unmatched_ais": p.n_merch, **asdict(r)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scenario_summary.csv", index=False)
    return df


def h1_ais_rate(n):
    """H1 無発信の逆説: 周囲のAIS発信率が上がるほど、非発信の軍艦は特定されやすい。"""
    rates = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    rows = []
    for name in SCENARIOS:
        base = scenario_params(name)
        for a in rates:
            r = simulate(replace(base, ais_rate=a), n_trials=n, seed=2)
            rows.append({"scenario": name, "ais_rate": a, **asdict(r)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "h1_ais_rate.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, g in df.groupby("scenario", sort=False):
        ax[0].plot(g.ais_rate, g.p_identify, marker="o", label=EN[name])
        ax[1].plot(g.ais_rate, g.precision, marker="o", label=EN[name])
    ax[0].set(xlabel="AIS broadcast rate of surrounding vessels", ylabel="P(identified within 24 h)",
              title="H1: identification of a non-AIS warship", ylim=(0, 1.02))
    ax[1].set(xlabel="AIS broadcast rate of surrounding vessels", ylabel="Precision",
              title="H1: share of true warships among alerts", ylim=(0, 1.02))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "h1_ais_rate.png", dpi=150)
    plt.close(fig)
    return df


def h2_mosaic(n_subset, n_loo, scenario="近未来"):
    """H2 モザイク効果: 提供者の組み合わせが増えるほど特定率が上がり、
    1社を除いても特定率はほとんど下がらない。"""
    base = scenario_params(scenario)
    sensors = base.sensors
    rows = []
    for k in range(1, len(sensors) + 1):
        for combo in itertools.combinations(sensors, k):
            r = simulate(replace(base, sensors=combo), n_trials=n_subset, seed=3, n_fp_trials=n_subset)
            rows.append({"n_providers": k, "providers": "+".join(s.name for s in combo),
                         "public_only": all(s.public for s in combo), **asdict(r)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "h2_mosaic_subsets.csv", index=False)

    full = simulate(base, n_trials=n_loo, seed=4)
    loo = [{"removed": "(none)", **asdict(full)}]
    for s in sensors:
        r = simulate(replace(base, sensors=tuple(x for x in sensors if x is not s)), n_trials=n_loo, seed=4)
        loo.append({"removed": s.name, **asdict(r)})
    dloo = pd.DataFrame(loo)
    dloo.to_csv(OUT / "h2_leave_one_out.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(df.n_providers + np.random.default_rng(0).uniform(-0.15, 0.15, len(df)),
                  df.p_identify, s=10, alpha=0.5, label="each combination")
    agg = df.groupby("n_providers").p_identify.agg(["mean", "max"])
    ax[0].plot(agg.index, agg["mean"], "k-o", label="mean")
    ax[0].plot(agg.index, agg["max"], "r--", label="max")
    pub = df[df.public_only]
    ax[0].scatter(pub.n_providers, pub.p_identify, marker="x", c="g", s=40, label="public data only")
    ax[0].set(xlabel="Number of data providers combined", ylabel="P(identified within 24 h)",
              title=f"H2: mosaic effect ({EN[scenario]})", ylim=(0, 1.02))
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    labels = ["(none)" if x == "(none)" else EN[x] for x in dloo.removed]
    ax[1].barh(labels, dloo.p_identify)
    ax[1].invert_yaxis()
    ax[1].set(xlabel="P(identified within 24 h)", title="H2: removing one provider", xlim=(0, 1.02))
    ax[1].grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "h2_mosaic.png", dpi=150)
    plt.close(fig)
    return df, dloo


def h3_revisit_density(n):
    """H3 極限シナリオ: 再訪が速く処理が即時なほど、背景の闇漁船が多い海域でも特定される。"""
    base = default_params()
    mults = [1, 2, 4, 8, 16, 24]
    darks = [100, 300, 1000, 3000]
    rows = []
    for m in mults:
        sens = tuple(replace(s, revisit_per_day=s.revisit_per_day * m) if s.kind != "NIGHT" else s
                     for s in base.sensors)
        delay = float(np.interp(np.log(m), [0, np.log(24)], [6.0, 0.1]))
        for d in darks:
            n_total = int(round(d / (1 - base.ais_rate)))
            p = replace(base, sensors=sens, n_total=n_total, processing_delay_h=delay)
            r = simulate(p, n_trials=n, seed=5)
            rows.append({"revisit_mult": m, "n_dark_fish": d, "processing_delay_h": delay, **asdict(r)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "h3_revisit_density.csv", index=False)

    piv = df.pivot(index="n_dark_fish", columns="revisit_mult", values="p_identify")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    im = ax.imshow(piv.values, origin="lower", aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(mults)), [f"x{m}" for m in mults])
    ax.set_yticks(range(len(darks)), darks)
    for i in range(len(darks)):
        for j in range(len(mults)):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < 0.6 else "k", fontsize=8)
    ax.set(xlabel="Revisit multiplier vs. current (processing delay shrinks 6 h -> 0.1 h)",
           ylabel="Dark (non-AIS) vessels at sea", title="H3: P(identified within 24 h)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(OUT / "h3_revisit_density.png", dpi=150)
    plt.close(fig)
    return df


def sensitivity_emcon(n, scenario="近未来"):
    """感度分析: 軍艦の電波管制（RFで軍用電波を捉えられる確率の低下）と、
    闇漁船の船長分布の仮定を変えたときの特定率。RQ2（シグネチャ管理）への接続用。"""
    base = scenario_params(scenario)
    rows = []
    for prf in [0.5, 0.2, 0.05, 0.0]:
        rf = dict(base.p_rf_mil, W=prf)
        for big in [0.01, 0.03, 0.10]:  # 闇漁船のうち >100m に見える割合
            pl = dict(base.p_len, FISH=(0.85, 0.15 - big, big))
            r = simulate(replace(base, p_rf_mil=rf, p_len=pl), n_trials=n, seed=6)
            rows.append({"scenario": scenario, "p_rf_mil_warship": prf,
                         "fish_share_gt100m": big, **asdict(r)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sensitivity_emcon_length.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n, n_sub, n_loo = (300, 150, 300) if a.quick else (1000, 400, 1000)
    OUT.mkdir(exist_ok=True)

    p = default_params()
    meta = {"ais_rate_used": p.ais_rate, "calibrated_from_gfw": (HERE / "data" / "gfw_summary.json").exists(),
            "n_trials": n, "n_trials_subsets": n_sub, "quick": a.quick}
    (OUT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(run_scenarios(n).round(3).to_string(index=False))
    h1_ais_rate(n)
    _, loo = h2_mosaic(n_sub, n_loo)
    print(loo[["removed", "p_identify", "precision"]].round(3).to_string(index=False))
    h3_revisit_density(n)
    print(sensitivity_emcon(n).round(3)[["p_rf_mil_warship", "fish_share_gt100m", "p_identify", "precision"]]
          .to_string(index=False))
    print("done ->", OUT)


if __name__ == "__main__":
    main()
