"""モデルの基本的な性質の確認（pytest）。"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import simulate  # noqa: E402
from params import scenario_params  # noqa: E402

N = 300


def test_no_sensors_no_identification():
    p = replace(scenario_params("近未来"), sensors=())
    assert simulate(p, n_trials=50).p_identify == 0.0


def test_more_providers_help():
    p = scenario_params("近未来")
    one = simulate(replace(p, sensors=p.sensors[:1]), n_trials=N, seed=1).p_identify
    full = simulate(p, n_trials=N, seed=1).p_identify
    assert full > one


def test_h1_higher_ais_rate_reduces_false_alarms():
    # 周囲のAIS発信率が上がると、候補（無発信船）が減り、誤検出が減って適合率が上がる
    p = scenario_params("近未来")
    lo = simulate(replace(p, ais_rate=0.3), n_trials=1000, seed=2)
    hi = simulate(replace(p, ais_rate=0.99), n_trials=1000, seed=2)
    assert hi.false_alarms < lo.false_alarms
    assert hi.precision > lo.precision


def test_extreme_beats_current():
    cur = simulate(scenario_params("現状相当"), n_trials=N, seed=3).p_identify
    ext = simulate(scenario_params("極限（常時観測）"), n_trials=N, seed=3).p_identify
    assert ext > cur
