"""確率モデル（モンテカルロ）：AIS非発信の船を、複数の提供者のデータを組み合わせて
「軍艦」と特定できるかを評価する。

手順（1回の試行）:
  1. 各提供者の観測機会をポアソン過程で発生させる（評価時間 window_h）。
  2. 観測機会ごとに、確率 p_obs で対象を捉え、その船の真の区分に従って特徴量を得る
     （SAR=船長区分、光学=軍艦らしさ、RF=軍用電波、夜間光=集魚灯）。
  3. 観測と観測の間隔 g が開くほど同一船として結びつけにくい（確率 exp(-g/τ)）。
     結びつけに失敗すると、それまでの証拠は失われ、新しい航跡として数え直す。
  4. 航跡ごとに、区分 {W, FISH, MERCH} の事後確率をベイズ更新する。
     事前確率は海域内の各区分の数に比例する（AIS非発信の候補が多いほど特定しにくい）。
  5. 事後確率 P(W) が閾値を超え、処理時間を足しても評価時間内なら「特定」とする。

真の区分が W の試行から「特定率」と「特定までの時間」を、FISH・MERCH の試行から
「誤検出率」を求め、海域全体の誤検出数と適合率（特定のうち本物の軍艦の割合）を出す。

注意: 特徴量は条件付き独立と仮定している（ナイーブベイズ）。実際には相関があるため、
結果は「組み合わせの効果の上限寄り」の見積もりになる。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from params import CLASSES, Params


@dataclass
class Result:
    p_identify: float  # 軍艦1隻が評価時間内に特定される確率
    median_time_h: float  # 特定までの時間の中央値（特定された試行のみ、無ければnan）
    fpr_fish: float  # 闇漁船1隻が誤って軍艦と判定される確率
    fpr_merch: float  # 照合漏れ商船1隻が誤って軍艦と判定される確率
    false_alarms: float  # 海域全体で期待される誤検出数
    precision: float  # 特定のうち本物の軍艦の割合


def _likelihood(p: Params, sensor, true_cls: str, rng: np.random.Generator):
    """観測1回分の特徴量を発生させ、各区分の尤度ベクトルを返す。"""
    k = sensor.kind
    if k == "SAR":
        probs = p.p_len[true_cls]
        idx = rng.choice(3, p=probs)
        return np.array([p.p_len[c][idx] for c in CLASSES])
    if k == "OPT":
        table = p.p_opt_mil_hr if "高分解能" in sensor.name else p.p_opt_mil_mr
        hit = rng.random() < table[true_cls]
        return np.array([table[c] if hit else 1 - table[c] for c in CLASSES])
    if k == "RF":
        hit = rng.random() < p.p_rf_mil[true_cls]
        return np.array([p.p_rf_mil[c] if hit else 1 - p.p_rf_mil[c] for c in CLASSES])
    if k == "NIGHT":
        hit = rng.random() < p.p_light[true_cls]
        return np.array([p.p_light[c] if hit else 1 - p.p_light[c] for c in CLASSES])
    raise ValueError(k)


def _events(p: Params, rng: np.random.Generator):
    """評価時間内の観測機会（時刻, 提供者）を時刻順に返す。"""
    ev = []
    for s in p.sensors:
        lam = s.revisit_per_day * p.window_h / 24.0
        n = rng.poisson(lam)
        if n:
            ev.extend((t, s) for t in rng.uniform(0, p.window_h, n))
    ev.sort(key=lambda x: x[0])
    return ev


def _trial(p: Params, true_cls: str, prior: np.ndarray, rng: np.random.Generator):
    """1回の試行。特定された時刻（時間）を返す。特定されなければ None。"""
    logprior = np.log(np.clip(prior, 1e-300, None))
    logpost = logprior.copy()
    last_t = None
    for t, s in _events(p, rng):
        if rng.random() >= s.p_obs:
            continue
        if last_t is not None:
            g = t - last_t
            linked = g <= p.coincident_h or rng.random() < math.exp(-g / p.track_tau_h)
            if not linked:
                logpost = logprior.copy()  # 航跡が切れ、証拠をリセット
        last_t = t
        logpost = logpost + np.log(np.clip(_likelihood(p, s, true_cls, rng), 1e-12, None))
        post = np.exp(logpost - logpost.max())
        post /= post.sum()
        if post[0] >= p.threshold:
            t_id = t + p.processing_delay_h
            return t_id if t_id <= p.window_h else None
    return None


def simulate(p: Params, n_trials: int = 2000, seed: int = 0, n_fp_trials: int | None = None) -> Result:
    """n_fp_trials: 誤検出率（まれな事象）を推定する試行回数。既定は n_trials の5倍。"""
    n_fp = n_fp_trials or 5 * n_trials
    rng = np.random.default_rng(seed)
    pri = p.priors()
    prior = np.array([pri[c] for c in CLASSES])

    times = [_trial(p, "W", prior, rng) for _ in range(n_trials)]
    hit = [x for x in times if x is not None]
    p_id = len(hit) / n_trials
    med = float(np.median(hit)) if hit else float("nan")

    fpr = {}
    for c in ("FISH", "MERCH"):
        fp = sum(_trial(p, c, prior, rng) is not None for _ in range(n_fp))
        fpr[c] = fp / n_fp

    fa = p.n_fish * fpr["FISH"] + p.n_merch * fpr["MERCH"]
    tp = p.n_warship * p_id
    precision = tp / (tp + fa) if (tp + fa) > 0 else float("nan")
    return Result(p_id, med, fpr["FISH"], fpr["MERCH"], fa, precision)
