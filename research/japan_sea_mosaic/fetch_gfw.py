"""Global Fishing Watch（GFW）の公開SAR船舶検出データから、日本海全体の集計値を取得する。

取得するのは海域全体・期間全体の合計値のみ（個々の船・位置は保存しない）:
  - SAR検出のうちAISと照合できた数（matched='true'）
  - 照合できなかった数（matched='false'）
  - 照合できなかった検出の「漁船らしさ」（neural_vessel_type）別の数

使い方（トークンは環境変数で渡す。リポジトリには書かない）:
    export GFW_TOKEN=...   # https://globalfishingwatch.org/our-apis/ で無料登録
    python fetch_gfw.py --start 2025-01-01 --end 2025-12-31

出力: data/gfw_summary.json（params.py が自動で読み込み、AIS発信率を置き換える）

API仕様: https://globalfishingwatch.org/our-apis/documentation/docs/v3/4wings/report
（POSTでgeojsonを渡す。同時実行は1件まで、長い期間は月単位に分けて取得する）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
API = "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
DATASET = "public-global-sar-presence:latest"

# 日本海のおおまかな海域ポリゴン（経度, 緯度）。陸域を含む部分はSAR検出が無いため影響しない。
# 黄海・太平洋側をなるべく含まないよう手で引いた近似形状。
JAPAN_SEA = [
    (127.8, 35.0), (129.3, 34.6), (130.9, 34.0), (131.5, 34.6), (133.5, 35.6),
    (136.0, 36.0), (137.5, 37.2), (139.3, 38.0), (139.8, 40.0), (140.0, 41.5),
    (139.5, 42.5), (140.3, 43.3), (141.3, 43.3), (141.8, 45.4), (142.0, 46.5),
    (141.9, 51.5), (140.5, 51.5), (140.5, 48.5), (138.5, 46.5), (135.5, 43.5),
    (132.5, 42.8), (130.7, 42.3), (129.7, 41.0), (128.4, 38.5), (129.2, 37.0),
    (129.4, 35.5), (127.8, 35.0),
]


def months(start: date, end: date):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        a = date(y, m, 1)
        b = date(y + (m == 12), m % 12 + 1, 1)
        yield max(a, start), min(b, end)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def report(token: str, d0: date, d1: date, filt: str | None, group_by: str | None = None):
    params = {
        "spatial-resolution": "LOW",
        "temporal-resolution": "ENTIRE",
        "spatial-aggregation": "true",
        "datasets[0]": DATASET,
        "date-range": f"{d0.isoformat()},{d1.isoformat()}",
        "format": "JSON",
    }
    if filt:
        params["filters[0]"] = filt
    if group_by:
        params["group-by"] = group_by
    body = {"geojson": {"type": "Polygon", "coordinates": [[list(p) for p in JAPAN_SEA]]}}
    for attempt in range(5):
        r = requests.post(API, params=params, json=body,
                          headers={"Authorization": f"Bearer {token}"}, timeout=180)
        if r.status_code in (429, 524):  # 同時実行制限・タイムアウト
            time.sleep(20 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"GFW API failed: {r.status_code} {r.text[:200]}")


def total_detections(js) -> tuple[float, dict]:
    """レスポンスから detections を合計する（group-by 指定時は区分ごとにも）。"""
    tot, by = 0.0, {}
    for entry in js.get("entries", []):
        for _, rows in entry.items():
            for row in rows or []:
                v = float(row.get("detections") or 0)
                tot += v
                key = row.get("neural_vessel_type") or row.get("neuralVesselType")
                if key is not None:
                    by[key] = by.get(key, 0.0) + v
    return tot, by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2025-12-31")
    a = ap.parse_args()
    token = os.environ.get("GFW_TOKEN")
    if not token:
        sys.exit("環境変数 GFW_TOKEN が未設定です（README参照）。")

    d0, d1 = date.fromisoformat(a.start), date.fromisoformat(a.end)
    monthly = []
    for s, e in months(d0, d1):
        matched, _ = total_detections(report(token, s, e, "matched='true'"))
        unmatched, _ = total_detections(report(token, s, e, "matched='false'"))
        _, by_type = total_detections(report(token, s, e, "matched='false'", group_by="NEURAL_VESSEL_TYPE"))
        monthly.append({"month": s.strftime("%Y-%m"), "matched": matched, "unmatched": unmatched,
                        "unmatched_by_type": by_type})
        print(monthly[-1], flush=True)

    m = sum(x["matched"] for x in monthly)
    u = sum(x["unmatched"] for x in monthly)
    out = {
        "source": f"Global Fishing Watch 4Wings API, {DATASET}",
        "region": "Japan Sea (approximate polygon in fetch_gfw.py)",
        "period": [a.start, a.end],
        "matched_total": m,
        "unmatched_total": u,
        "ais_matched_share": m / (m + u) if (m + u) else None,
        "monthly": monthly,
        "note": "海域全体・月単位の合計値のみ。個々の船舶の位置や識別情報は保存していない。",
    }
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data" / "gfw_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AIS matched share:", out["ais_matched_share"])


if __name__ == "__main__":
    main()
