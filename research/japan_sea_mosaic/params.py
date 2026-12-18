"""日本海モザイク分析のパラメータ。

値はすべて「仮定」であり、根拠を併記する。data/gfw_summary.json があれば、
AIS発信率（SAR検出のうちAISと照合できた割合）を公開データの観測値で置き換える。

安全保障上の配慮:
  - 特定の艦艇・艦種・実在部隊の値は使わない。軍艦は「AISを発信しない大型の政府船舶」
    という一般的な仮想の目標として扱う。
  - 公開データは海域全体の集計値だけを使い、個々の船舶の位置は扱わない。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 船の区分。W=仮想の軍艦（AIS非発信）、FISH=AISを発信しない漁船、
# MERCH=AISを発信しているがSAR検出と照合に失敗した商船など（照合漏れ）
CLASSES = ("W", "FISH", "MERCH")

# SARで推定した船長の区分（GFW/Sentinel-2の長さ区分 <20, 20-60, 60-100, >100 m を3つに統合）
LENGTH_BINS = ("<60m", "60-100m", ">100m")


@dataclass(frozen=True)
class Sensor:
    """一つのデータ提供者（衛星群）。"""

    name: str
    kind: str  # "SAR" | "OPT" | "RF" | "NIGHT"
    revisit_per_day: float  # 対象海域の任意の点を観測する平均回数/日
    p_obs: float  # 1回の観測機会で対象を捉える確率（雲・観測幅・検出率をまとめたもの）
    public: bool = False  # 無料公開データか


@dataclass(frozen=True)
class Params:
    # --- 背景の船舶（日本海の同時在海数の仮定） ---
    n_total: int = 2500  # SARで検出できる規模の船の同時在海数（仮定）
    ais_rate: float = 0.60  # うちAISを発信している割合（GFWで校正可能）
    mismatch_rate: float = 0.02  # AIS発信船がSAR検出と照合できない割合（照合漏れ）
    n_warship: int = 1  # 評価対象の仮想の軍艦の数（1隻あたりの指標を出す）

    # --- 特徴量の条件付き確率 P(特徴 | 区分) ---
    # SARの船長区分: 軍艦は大型、闇漁船は小〜中型、照合漏れの商船は大型が多い
    p_len: dict = field(default_factory=lambda: {
        "W": (0.05, 0.15, 0.80),
        "FISH": (0.85, 0.12, 0.03),
        "MERCH": (0.20, 0.25, 0.55),
    })
    # 光学: 「軍艦らしい」と分類される確率（高分解能と中分解能で別）
    p_opt_mil_hr: dict = field(default_factory=lambda: {"W": 0.85, "FISH": 0.01, "MERCH": 0.02})
    p_opt_mil_mr: dict = field(default_factory=lambda: {"W": 0.40, "FISH": 0.03, "MERCH": 0.06})
    # RF: 軍用と判別できるレーダ・通信の電波を捉える確率（軍艦は電波管制中なら下がる）
    p_rf_mil: dict = field(default_factory=lambda: {"W": 0.50, "FISH": 0.01, "MERCH": 0.01})
    # 夜間光（VIIRS）: イカ釣り漁船の集魚灯
    p_light: dict = field(default_factory=lambda: {"W": 0.05, "FISH": 0.50, "MERCH": 0.10})

    # --- 追跡・判定 ---
    track_tau_h: float = 3.0  # 観測間隔g時間で同一船と結びつけられる確率 exp(-g/τ)
    coincident_h: float = 0.5  # この時間内の観測は必ず同一船として結びつく
    threshold: float = 0.90  # 「軍艦と特定」とみなす事後確率
    window_h: float = 24.0  # 評価時間
    processing_delay_h: float = 6.0  # 観測から判定までの処理時間

    sensors: tuple = ()

    # 派生量
    @property
    def n_ais(self) -> float:
        return self.n_total * self.ais_rate

    @property
    def n_fish(self) -> float:
        return self.n_total * (1.0 - self.ais_rate)

    @property
    def n_merch(self) -> float:
        return self.n_ais * self.mismatch_rate

    def priors(self) -> dict:
        counts = {"W": self.n_warship, "FISH": self.n_fish, "MERCH": self.n_merch}
        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}


def sensors_current() -> tuple:
    """現状相当の提供者構成（汎用名。根拠はREADME参照）。"""
    return (
        Sensor("公開SAR", "SAR", revisit_per_day=0.4, p_obs=0.90, public=True),
        Sensor("商用SAR-A", "SAR", revisit_per_day=2.0, p_obs=0.90),
        Sensor("商用SAR-B", "SAR", revisit_per_day=1.5, p_obs=0.90),
        Sensor("中分解能光学", "OPT", revisit_per_day=1.0, p_obs=0.45),  # 雲なし確率込み
        Sensor("高分解能光学", "OPT", revisit_per_day=1.0, p_obs=0.40),
        Sensor("商用RF", "RF", revisit_per_day=3.0, p_obs=0.80),
        Sensor("公開夜間光", "NIGHT", revisit_per_day=1.0, p_obs=0.50, public=True),
    )


SCENARIOS = {
    # 再訪頻度の倍率、処理時間
    "現状相当": dict(revisit_mult=1.0, processing_delay_h=6.0),
    "近未来": dict(revisit_mult=4.0, processing_delay_h=1.0),
    "極限（常時観測）": dict(revisit_mult=24.0, processing_delay_h=0.1),
}


def scenario_params(name: str, base: Params | None = None) -> Params:
    base = base or default_params()
    s = SCENARIOS[name]
    sens = tuple(
        replace(x, revisit_per_day=x.revisit_per_day * s["revisit_mult"])
        # 夜間光は1日1回の夜間観測なので増やさない
        if x.kind != "NIGHT" else x
        for x in base.sensors
    )
    return replace(base, sensors=sens, processing_delay_h=s["processing_delay_h"])


def default_params() -> Params:
    p = Params(sensors=sensors_current())
    summary = HERE / "data" / "gfw_summary.json"
    if summary.exists():
        d = json.loads(summary.read_text(encoding="utf-8"))
        rate = d.get("ais_matched_share")
        if rate is not None and 0.0 < rate < 1.0:
            p = replace(p, ais_rate=float(rate))
    return p
