"""
Market Signal Detector v8-fast — 완전 자동화
=================================================
v8 React 도구의 모든 로직을 정확히 Python으로 포팅:
  ✅ 10개 점수 함수 (VIX squeeze 포함)
  ✅ 4단계 Regime detection
  ✅ Mid-Decline 매수 함정 게이트
  ✅ Score Momentum 추세
  ✅ ±15% PROB_TABLE
"""
import os
import sys
import html
import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

# 환경변수
TG_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
FRED_API_KEY = os.getenv("FRED_API_KEY")

STATE_FILE = Path("previous_signal.json")
ALERT_ON_LEVEL_CHANGE = True
ALERT_ON_DAILY_REPORT = False

# ── 장중 봉 제외 (2026-10-29 감사) ──────────────────────────────
# GitHub 예약 실행이 2~6시간 밀려 저녁 실행 대부분이 뉴욕 장중에 돈다.
# 백테스트는 종가 기준이므로, 뉴욕 16:15 전이면 오늘 봉(장중 가격)을 버리고 전일 종가로 판정한다.
NY = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")
MARKET_FINAL_HHMM = (16, 15)
FRED_MAX_AGE_DAYS = 10   # 연휴 포함 정상 지연은 4~5일 이내

# ── 확정 재판정 (2026-12-01) ─────────────────────────────────────
# CNN F&G는 당일 값을 다음 날 고쳐 쓴다(관찰 최대 ±9점). 아침 실행은 고치기 전 값(잠정), 백테스트는 고친 값.
# 매 실행에서 같은 원자료를 하루 당겨(AS_OF = 직전 종가일) 고친 F&G로 한 번 더 판정하고,
# 행동 등급(STRONG_BUY·CRASH_BUY 여부)이 잠정 판정과 다르면 정정 알림을 보낸다.
_RAW = {}      # 실행 1회 동안 원자료 캐시 (재판정에서 다시 요청하지 않음)
AS_OF = None   # 재판정 기준 뉴욕 날짜(datetime.date). None이면 최신 종가로 정상 판정


def utc_now_iso():
    """PWA가 시간대를 정확히 읽도록 UTC(+00:00) 포함 ISO 문자열"""
    return datetime.now(timezone.utc).isoformat()


def kst_now_str():
    return datetime.now(KST).strftime("%Y-%m-%d %H:%M")


def is_intraday_now():
    now = datetime.now(NY)
    return now.weekday() < 5 and (now.hour, now.minute) < MARKET_FINAL_HHMM


def drop_intraday_bar(df):
    """마지막 행이 뉴욕 기준 오늘이고 아직 16:15 전이면 제거"""
    if df is None or len(df) == 0:
        return df
    last = df.index[-1]
    last_date = (last.tz_convert(NY) if getattr(last, "tzinfo", None) else last).date()
    now = datetime.now(NY)
    if last_date == now.date() and (now.hour, now.minute) < MARKET_FINAL_HHMM:
        print(f"   ⏸ 장중 봉 제외 ({last_date})")
        return df.iloc[:-1]
    return df


# ════════════════════════════════════════════════════════════════
# 1. 데이터 수집
# ════════════════════════════════════════════════════════════════

def _ny_date(ts):
    return (ts.tz_convert(NY) if getattr(ts, "tzinfo", None) else ts).date()


def fetch_yahoo(ticker, period="2y"):
    try:
        key = ("yahoo", ticker, period)
        if key not in _RAW:
            _RAW[key] = yf.Ticker(ticker).history(period=period, interval="1d")
        h = _RAW[key]
        h = h[h["Close"].notna()]   # 마지막 행 Close가 NaN이면 round(nan)에서 저장 실패 (2026-11-03)
        h = drop_intraday_bar(h)
        if AS_OF is not None and h is not None:
            h = h[[_ny_date(i) <= AS_OF for i in h.index]]
        return h
    except Exception as e:
        print(f"❌ {ticker}: {e}")
        return None


def fetch_fred(series_id):
    if not FRED_API_KEY:
        print("⚠️ FRED_API_KEY 없음")
        return None
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series_id, "api_key": FRED_API_KEY,
              "file_type": "json", "sort_order": "desc", "limit": 200}
    try:
        key = ("fred", series_id)
        if key not in _RAW:
            r = requests.get(url, params=params, timeout=15)
            _RAW[key] = r.json()["observations"]
        data = _RAW[key]
        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna()
        if AS_OF is not None:
            # 재판정: 잠정 판정 때와 같은 조건(판정일 전날까지 관측)으로 맞춰 F&G 차이만 보이게 함
            df = df[df["date"] < pd.Timestamp(AS_OF)].reset_index(drop=True)
        # 최신 관측이 오래됐으면 결측 처리 → 결측 알림 (조용히 옛 값을 쓰지 않음, 2026-11-03)
        age = (pd.Timestamp.now().normalize() - df.iloc[0]["date"]).days
        if age > FRED_MAX_AGE_DAYS:
            print(f"❌ FRED {series_id}: 최신 관측 {df.iloc[0]['date'].date()} ({age}일 전) → 결측 처리")
            return None
        return df
    except Exception as e:
        print(f"❌ FRED {series_id}: {e}")
        return None


FG_DEBUG = {}   # CNN 원자료 진단 (2026-11-13): 아침 실행 값이 확정값과 다른 원인 추적용


def fetch_fear_greed():
    """CNN Fear & Greed Index (주식 sentiment) - alternative.me는 비트코인 fallback
    
    GitHub Actions 환경에서 CNN의 비공식 API에 접근 (production.dataviz.cnn.io).
    
    반환 DataFrame 호환성:
      - 컬럼 'value': float/int (최신값)
      - iloc[0]['value']: 가장 최근값
      - iloc[N]['value']: N일 전 값 (대략)
      - 호출자가 int() 변환하므로 float도 OK
    """
    from datetime import datetime, timedelta
    import pandas as pd
    
    # 1차 시도: CNN F&G (주식 sentiment, 정확)
    try:
        start_date = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d")
        url = f"https://production.dataviz.cnn.io/index/fearandgreed/graphdata/{start_date}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36',
            'accept': 'application/json',
        }
        if ("cnn",) not in _RAW:
            r = requests.get(url, headers=headers, timeout=15)
            _RAW[("cnn",)] = r.json() if r.status_code == 200 else None
        data = _RAW[("cnn",)]
        if data is not None:
            hist = data.get("fear_and_greed_historical", {}).get("data", [])
            try:
                if AS_OF is not None:
                    raise StopIteration   # 재판정에서는 진단 기록을 덮어쓰지 않음
                top = data.get("fear_and_greed") or {}
                tail = sorted(hist, key=lambda p: p.get("x", 0))[-3:]
                FG_DEBUG.update({
                    "fetched_utc": utc_now_iso(),
                    "top_score": round(float(top["score"]), 1) if top.get("score") is not None else None,
                    "top_timestamp": str(top.get("timestamp")) if top.get("timestamp") is not None else None,
                    "top_previous_close": round(float(top["previous_close"]), 1) if top.get("previous_close") is not None else None,
                    "last_points": [{"t_utc": pd.to_datetime(p["x"], unit="ms").strftime("%Y-%m-%dT%H:%M"),
                                     "v": round(float(p["y"]), 1)} for p in tail],
                })
                print(f"      CNN 원자료: {json.dumps(FG_DEBUG, ensure_ascii=False)}")
            except StopIteration:
                pass
            except Exception as e:
                print(f"      (F&G 진단 기록 실패: {e})")
            if len(hist) > 0:
                df = pd.DataFrame(hist)
                # x = unix timestamp(ms), y = F&G 값
                df["timestamp_ms"] = pd.to_numeric(df["x"])
                df["date"] = pd.to_datetime(df["timestamp_ms"], unit="ms").dt.normalize()
                df["value"] = pd.to_numeric(df["y"]).round().astype(int)  # int 변환 (호환성)
                
                # 최신순 정렬
                df = df.sort_values("date", ascending=False).reset_index(drop=True)
                
                # 중복 날짜 제거 (CNN이 가끔 동일 날짜 다른 값 보냄)
                df = df.drop_duplicates(subset="date", keep="first").reset_index(drop=True)

                # 장중이면 오늘(뉴욕 날짜) 실시간 값 대신 전일 마감 값 사용 (2026-10-29)
                if is_intraday_now():
                    today_ny = pd.Timestamp(datetime.now(NY).date())
                    df = df[df["date"] < today_ny].reset_index(drop=True)
                if AS_OF is not None:
                    df = df[df["date"] <= pd.Timestamp(AS_OF)].reset_index(drop=True)
                
                # 30일 전 값을 정확한 날짜로 찾기 (인덱스가 아니라)
                target_1m = df.iloc[0]["date"] - pd.Timedelta(days=30)
                idx_1m = (df["date"] - target_1m).abs().idxmin()
                
                # iloc[29] 호환을 위해 인덱스 조정
                # 호출자가 fg.iloc[min(29, len(fg)-1)] 호출하므로
                # idx_1m 위치로 데이터 재정렬 가능
                # 간단히는 그대로 두고 정렬만 보장
                
                print(f"  ✓ CNN F&G (주식): 최신값 {df.iloc[0]['value']} (날짜 {df.iloc[0]['date'].date()})")
                if len(df) > idx_1m:
                    print(f"      30일 전: {df.iloc[idx_1m]['value']} (날짜 {df.iloc[idx_1m]['date'].date()})")
                
                return df[["value", "date"]]
    except Exception as e:
        print(f"   ⚠️ CNN F&G 실패: {e}")
    
    # 2차 fallback: whit3rabbit CNN F&G CSV (주식 sentiment, 약 1일 지연)
    #   alternative.me(비트코인 F&G)는 2026-10-28 제거 — 주식 신호를 오염시킴
    print("   ⚠️ CNN API 실패 → GitHub CSV 백업 시도")
    try:
        import io
        if ("fgcsv",) not in _RAW:
            r = requests.get("https://raw.githubusercontent.com/whit3rabbit/fear-greed-data/main/fear-greed.csv", timeout=15)
            r.raise_for_status()
            _RAW[("fgcsv",)] = r.text
        df = pd.read_csv(io.StringIO(_RAW[("fgcsv",)])).rename(columns={"Date": "date", "Fear Greed": "value"})
        df["date"] = pd.to_datetime(df["date"])
        if AS_OF is not None:
            df = df[df["date"] <= pd.Timestamp(AS_OF)]
        df["value"] = pd.to_numeric(df["value"]).round().astype(int)
        df = df.sort_values("date", ascending=False).drop_duplicates("date").reset_index(drop=True)
        lag = (pd.Timestamp.now().normalize() - df.iloc[0]["date"]).days
        if lag > 5:
            raise ValueError(f"CSV stale ({lag}일)")
        print(f"  ✓ CNN F&G (CSV 백업): {df.iloc[0]['value']} ({df.iloc[0]['date'].date()})")
        return df[["value", "date"]]
    except Exception as e:
        print(f"❌ F&G 전체 실패 → 점수 0 처리: {e}")
        return None   # 비트코인 지수로 대체하지 않음


def compute_rsi(prices, period=14):
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def collect_data():
    print("📊 데이터 수집 중...")
    d = {}
    
    spx = fetch_yahoo("^GSPC")
    if spx is not None and len(spx) >= 200:
        curr = float(spx["Close"].iloc[-1])
        ma200 = float(spx["Close"].rolling(200).mean().iloc[-1])
        high52w = float(spx["Close"].iloc[-252:].max())
        d["sp500"] = {"current": curr, "ma200": ma200, "high52w": high52w,
                      "low52w": float(spx["Close"].iloc[-252:].min())}
        d["asof"] = _ny_date(spx.index[-1])   # 이 판정이 쓰는 종가일 (뉴욕)
        d["prev_close"] = _ny_date(spx.index[-2]) if len(spx) >= 2 else None
        print(f"  ✓ SPX {curr:.0f} (MA200 {(curr/ma200-1)*100:+.1f}%, DD {(curr/high52w-1)*100:+.1f}%)")
    
    ndx = fetch_yahoo("^IXIC")
    if ndx is not None and len(ndx) >= 200:
        curr = float(ndx["Close"].iloc[-1])
        high52w = float(ndx["Close"].iloc[-252:].max())
        d["nasdaq"] = {"current": curr, "high52w": high52w,
                       "low52w": float(ndx["Close"].iloc[-252:].min()),
                       "ma200": float(ndx["Close"].rolling(200).mean().iloc[-1])}
        print(f"  ✓ IXIC(나스닥 종합) {curr:.0f} (DD {(curr/high52w-1)*100:+.1f}%)")
    
    vix = fetch_yahoo("^VIX")
    if vix is not None and len(vix) >= 90:
        curr = float(vix["Close"].iloc[-1])
        avg3m = float(vix["Close"].iloc[-63:].mean())
        v3mago = float(vix["Close"].iloc[-63])
        d["vix"] = {"current": curr, "avg3m": avg3m, "value3mAgo": v3mago}
        print(f"  ✓ VIX {curr:.1f} (3M slope {(curr-v3mago)/v3mago*100:+.0f}%)")
    
    if spx is not None:
        weekly = spx["Close"].resample("W").last()
        rsi_w = compute_rsi(weekly, 14)
        if not rsi_w.empty:
            d["rsi"] = {"weekly": float(rsi_w.iloc[-1])}
            print(f"  ✓ RSI(W) {rsi_w.iloc[-1]:.1f}")
    
    dgs10 = fetch_fred("DGS10")
    dgs2 = fetch_fred("DGS2")
    if dgs10 is not None and dgs2 is not None:
        y10 = float(dgs10.iloc[0]["value"])
        y2 = float(dgs2.iloc[0]["value"])
        d["yieldCurve"] = {"y10": y10, "y2": y2, "tenMinus2y": y10 - y2}
        print(f"  ✓ 2y/10y {y10-y2:+.2f}%")
    
    hy = fetch_fred("BAMLH0A0HYM2")
    if hy is not None:
        curr = float(hy.iloc[0]["value"]) * 100
        target_6m = pd.Timestamp.now() - pd.DateOffset(months=6)
        idx_6m = (hy["date"] - target_6m).abs().idxmin()
        v6m = float(hy.loc[idx_6m, "value"]) * 100
        roc6m = (curr - v6m) / v6m * 100 if v6m > 0 else 0
        d["hySpread"] = {"value": curr, "value6mAgo": v6m, "roc6m": roc6m}
        print(f"  ✓ HY {curr:.0f}bp (6M ROC {d['hySpread']['roc6m']:+.0f}%)")
    
    fg = fetch_fear_greed()
    if fg is not None:
        curr = int(fg.iloc[0]["value"])
        # 1개월 전 값: 'date' 컬럼 있으면 정확한 날짜 lookup, 없으면 인덱스 기반 (fallback)
        if "date" in fg.columns:
            target_1m = fg.iloc[0]["date"] - pd.Timedelta(days=30)
            idx_1m = (fg["date"] - target_1m).abs().idxmin()
            v1mago = int(fg.loc[idx_1m, "value"])
        else:
            v1mago = int(fg.iloc[min(29, len(fg) - 1)]["value"])
        d["fearGreed"] = {"value": curr, "value1mAgo": v1mago, "change1m": curr - v1mago,
                          "date": fg.iloc[0]["date"].date() if "date" in fg.columns else None}
        print(f"  ✓ F&G {curr} (1M {curr - v1mago:+d})")
    
    return d


# ════════════════════════════════════════════════════════════════
# 2. v8 점수 함수
# ════════════════════════════════════════════════════════════════

def score_vix(vix, vix_3m):
    if vix is None: return 0
    if vix >= 50: return 4
    if vix >= 40: return 3
    if vix >= 30: return 2
    if vix >= 20: return 0
    if vix <= 12 and vix_3m and vix < vix_3m * 0.85: return -2
    if vix <= 14: return -1
    return 0

def score_fg(fg):
    if fg is None: return 0
    if fg <= 10: return 3
    if fg <= 20: return 2
    if fg <= 30: return 1
    if fg >= 85: return -3
    if fg >= 75: return -2
    if fg >= 65: return -1
    return 0

def score_rsi(rsi):
    if rsi is None: return 0
    if rsi <= 30: return 2
    if rsi <= 35: return 1
    if rsi >= 75: return -2
    if rsi >= 70: return -1
    return 0

def score_ma(d):
    if d is None: return 0
    if d <= -20: return 3
    if d <= -10: return 2
    if d <= -5: return 1
    if d >= 18: return -3
    if d >= 12: return -2
    if d >= 8: return -1
    return 0

def score_dd(dd):
    if dd is None: return 0
    if dd <= -30: return 4
    if dd <= -25: return 3
    if dd <= -15: return 2
    if dd <= -10: return 1
    return 0

def score_hy(hy):
    if hy is None: return 0
    if hy >= 800: return 3
    if hy >= 600: return 2
    if hy >= 500: return 1
    if hy >= 400: return -1
    if hy >= 350: return -1
    return 0

def score_yc(spread):
    if spread is None: return 0
    if spread < -0.5: return -2
    if spread < 0: return -1
    if spread < 0.1: return -1
    return 0

def score_hy_momentum(roc):
    if roc is None: return 0
    if roc >= 50: return 3
    if roc >= 25: return 2
    if roc >= 10: return 1
    if roc <= -25: return 1
    return 0

def score_fg_momentum(change):
    if change is None: return 0
    if change >= 25: return -2
    if change >= 15: return -1
    if change <= -25: return 2
    if change <= -15: return 1
    return 0

def score_vix_slope(slope):
    if slope is None: return 0
    if slope >= 50: return -2
    if slope >= 25: return -1
    if slope <= -30: return 1
    return 0


WEIGHTS = {
    "vix": 1.0, "fg": 1.0, "rsi": 0.6, "ma": 0.7, "dd": 0.9,
    "hy": 1.0, "yc": 0.8, "hy_mom": 0.7, "fg_mom": 0.5, "vix_slope": 0.5,
}


# ════════════════════════════════════════════════════════════════
# 3. Regime + Mid-Decline + Momentum
# ════════════════════════════════════════════════════════════════

REGIME_WEIGHTS = {
    "BULL_EARLY": {"sell": 0.85, "buy": 1.00},
    "BULL_MID":   {"sell": 1.00, "buy": 1.00},
    "LATE_CYCLE": {"sell": 1.10, "buy": 0.95},
    "BEAR":       {"sell": 0.70, "buy": 1.10},
}


def compute_avg_dd(d):
    sp = d.get("sp500", {})
    nq = d.get("nasdaq", {})
    if not sp.get("current") or not sp.get("high52w"): return None
    if not nq.get("current") or not nq.get("high52w"): return None
    return ((sp["current"] / sp["high52w"] - 1) * 100 + (nq["current"] / nq["high52w"] - 1) * 100) / 2


def classify_regime(d):
    yc = d.get("yieldCurve", {}).get("tenMinus2y")
    hy = d.get("hySpread", {}).get("value")
    avg_dd = compute_avg_dd(d)
    sp = d.get("sp500", {})
    
    if avg_dd is not None and avg_dd <= -15:
        return {"regime": "BEAR", "label": "약세장 (큰 하락)",
                "desc": "매도 가중치 0.70x, 매수 1.10x"}
    if yc is not None and yc < 0.3 and hy is not None and hy >= 350:
        return {"regime": "LATE_CYCLE", "label": "후기 사이클",
                "desc": "매도 가중치 1.10x"}
    
    ma_dist = (sp.get("current", 0) / sp.get("ma200", 1) - 1) * 100 if sp.get("ma200") else 0
    if yc is not None and yc >= 1.5 and ma_dist < 10:
        return {"regime": "BULL_EARLY", "label": "초기 강세장",
                "desc": "매도 가중치 0.85x"}
    
    return {"regime": "BULL_MID", "label": "중기 강세장", "desc": "표준 가중치"}


def check_momentum_trend(d):
    info = {"deterioration": False, "recovery": False,
            "deteriorationFactors": [], "recoveryFactors": []}
    hy_roc = d.get("hySpread", {}).get("roc6m")
    fg_change = d.get("fearGreed", {}).get("change1m")
    vix_slope = None
    if d.get("vix", {}).get("current") and d.get("vix", {}).get("value3mAgo"):
        v = d["vix"]
        vix_slope = (v["current"] - v["value3mAgo"]) / v["value3mAgo"] * 100 if v["value3mAgo"] > 0 else 0
    
    if hy_roc is not None and hy_roc >= 10:
        info["deterioration"] = True
        info["deteriorationFactors"].append(f"HY ROC +{hy_roc:.0f}%")
    if vix_slope is not None and vix_slope >= 25:
        info["deterioration"] = True
        info["deteriorationFactors"].append(f"VIX slope +{vix_slope:.0f}%")
    if fg_change is not None and fg_change >= 10:
        info["deterioration"] = True
        info["deteriorationFactors"].append(f"F&G +{fg_change}")
    
    if hy_roc is not None and hy_roc <= -10:
        info["recovery"] = True
        info["recoveryFactors"].append(f"HY ROC {hy_roc:.0f}%")
    if vix_slope is not None and vix_slope <= -25:
        info["recovery"] = True
        info["recoveryFactors"].append(f"VIX slope {vix_slope:.0f}%")
    if fg_change is not None and fg_change <= -10:
        info["recovery"] = True
        info["recoveryFactors"].append(f"F&G {fg_change}")
    
    return info


def is_mid_decline(d):
    hy = d.get("hySpread", {})
    vix = d.get("vix", {}).get("current")
    fg = d.get("fearGreed", {}).get("value")
    hy_roc = hy.get("roc6m")
    hy_curr = hy.get("value")
    avg_dd = compute_avg_dd(d)
    
    if hy_roc is None or hy_roc < 25:
        return {"triggered": False, "factors": []}
    if hy_curr is None or hy_curr >= 1000:
        return {"triggered": False, "factors": []}
    if avg_dd is None or avg_dd <= -25:
        return {"triggered": False, "factors": []}
    
    if vix is not None:
        if vix >= 40: return {"triggered": False, "factors": []}
        if vix >= 25:
            if fg is not None and fg <= 20: return {"triggered": False, "factors": []}
            if avg_dd <= -20: return {"triggered": False, "factors": []}
    
    return {
        "triggered": True,
        "factors": [
            f"HY ROC +{hy_roc:.0f}%",
            f"HY {hy_curr:.0f}bp",
            f"DD {avg_dd:.0f}%",
            f"VIX {vix:.0f} 패닉 미달" if vix else "",
        ],
    }


# ════════════════════════════════════════════════════════════════
# 4. v8 게이트
# ════════════════════════════════════════════════════════════════

def apply_v8_gates(weighted, d):
    info = {"sellChecks": [], "sellConf": 0, "buyPanic": 0, "buyExtreme": 0,
            "regime": None, "momentum": None, "midDecline": None,
            "buyChecks": []}
    
    regime_info = classify_regime(d)
    info["regime"] = regime_info
    rw = REGIME_WEIGHTS[regime_info["regime"]]
    if weighted < 0: weighted *= rw["sell"]
    elif weighted > 0: weighted *= rw["buy"]
    
    # 매도 confirmation
    if weighted <= -3:
        sell_checks = []
        yc = d.get("yieldCurve", {}).get("tenMinus2y")
        hy = d.get("hySpread", {})
        sp = d.get("sp500", {})
        ma_dist = (sp["current"] / sp["ma200"] - 1) * 100 if sp.get("ma200") and sp.get("current") else None
        fg = d.get("fearGreed", {}).get("value")
        
        if yc is not None and yc < 0.1: sell_checks.append(("YC<0.1", yc))
        if hy.get("value", 0) >= 400: sell_checks.append(("HY≥400", hy["value"]))
        if ma_dist is not None and ma_dist >= 12: sell_checks.append(("MA+12%", f"{ma_dist:.1f}%"))
        if fg is not None and fg > 80: sell_checks.append(("F&G>80", fg))
        if hy.get("roc6m", 0) >= 25: sell_checks.append(("HY ROC≥25%", f"{hy['roc6m']:.0f}%"))
        
        info["sellChecks"] = sell_checks
        info["sellConf"] = len(sell_checks)
        
        if info["sellConf"] == 0:
            weighted = max(weighted, -3)
        elif info["sellConf"] == 1:
            weighted = max(weighted, -6.5)
    
    # Score Momentum 게이트
    momentum = check_momentum_trend(d)
    info["momentum"] = momentum
    if weighted <= -7 and not momentum["deterioration"]:
        weighted = max(weighted, -6.5)
    
    # 매수 패닉 게이트
    avg_dd = compute_avg_dd(d)
    if weighted >= 8:
        panic = 0
        buy_checks = []
        if d.get("vix", {}).get("current", 0) >= 30:
            panic += 1; buy_checks.append(("VIX≥30", d["vix"]["current"]))
        if avg_dd is not None and avg_dd <= -15:
            panic += 1; buy_checks.append(("DD≤-15%", f"{avg_dd:.1f}%"))
        if d.get("hySpread", {}).get("value", 0) >= 600:
            panic += 1; buy_checks.append(("HY≥600", d["hySpread"]["value"]))
        if d.get("fearGreed", {}).get("value", 100) <= 15:
            panic += 1; buy_checks.append(("F&G≤15", d["fearGreed"]["value"]))
        info["buyPanic"] = panic
        info["buyChecks"] = buy_checks
        if panic < 2:
            weighted = min(weighted, 7)
    
    # 매수 극단 게이트
    if weighted >= 13:
        extreme = 0
        if d.get("vix", {}).get("current", 0) >= 40: extreme += 1
        if avg_dd is not None and avg_dd <= -25: extreme += 1
        if d.get("hySpread", {}).get("value", 0) >= 800: extreme += 1
        if d.get("fearGreed", {}).get("value", 100) <= 10: extreme += 1
        info["buyExtreme"] = extreme
        if extreme < 3:
            weighted = min(weighted, 12)
    
    # Mid-Decline 게이트
    if weighted >= 4:
        md = is_mid_decline(d)
        info["midDecline"] = md
        if md["triggered"]:
            if weighted >= 13: weighted = min(weighted, 12)
            elif weighted >= 8: weighted = min(weighted, 7)
            else: weighted = min(weighted, 3)
    
    return weighted, info


def compute_v8(d):
    sp = d.get("sp500", {})
    vix = d.get("vix", {})
    fg = d.get("fearGreed", {})
    hy = d.get("hySpread", {})
    yc = d.get("yieldCurve", {})
    
    avg_dd = compute_avg_dd(d)
    ma_dist = (sp["current"] / sp["ma200"] - 1) * 100 if sp.get("ma200") and sp.get("current") else None
    vix_slope = None
    if vix.get("current") and vix.get("value3mAgo"):
        vix_slope = (vix["current"] - vix["value3mAgo"]) / vix["value3mAgo"] * 100 if vix["value3mAgo"] > 0 else 0
    
    raw = {
        "vix": score_vix(vix.get("current"), vix.get("avg3m")),
        "fg": score_fg(fg.get("value")),
        "rsi": score_rsi(d.get("rsi", {}).get("weekly")),
        "ma": score_ma(ma_dist),
        "dd": score_dd(avg_dd),
        "hy": score_hy(hy.get("value")),
        "yc": score_yc(yc.get("tenMinus2y")),
        "hy_mom": score_hy_momentum(hy.get("roc6m")),
        "fg_mom": score_fg_momentum(fg.get("change1m")),
        "vix_slope": score_vix_slope(vix_slope),
    }
    
    weighted = sum(s * WEIGHTS[k] for k, s in raw.items())
    weighted_final, gates = apply_v8_gates(weighted, d)
    
    if weighted_final >= 13: level = "CRASH_BUY"
    elif weighted_final >= 8: level = "STRONG_BUY"
    elif weighted_final >= 4: level = "BUY"
    elif weighted_final >= 1.5: level = "WATCH"
    elif weighted_final >= -1.5: level = "NEUTRAL"
    elif weighted_final >= -4: level = "CAUTION"
    elif weighted_final >= -7: level = "WARNING"
    elif weighted_final >= -10: level = "STRONG_SELL"
    else: level = "CRASH_WARNING"
    
    return {
        "level": level, "score": round(weighted_final, 2),
        "score_raw": round(weighted, 2), "raw_scores": raw, "gates": gates,
        "derived": {"avg_dd": round(avg_dd, 2) if avg_dd else None,
                    "ma_dist": round(ma_dist, 2) if ma_dist else None}
    }


# ════════════════════════════════════════════════════════════════
# 5. PROB_TABLE + Telegram
# ════════════════════════════════════════════════════════════════

# v14 등급표 (2026-11-03 정리). 기준선 = 아무 날 12M +15% 확률 46% (2011-2026). 근거: claude/strongbuy_*_2026-10-2x.md
PROB_TABLE = {
    # 사건 단위 재검증 (2026-10-28, 2011-2026): 일 단위 표본(254건)은 같은 위기를 반복 집계해 부풀려짐
    "CRASH_BUY":     {"tag": "★★★ 극단 투매 — 표본 2건뿐, 통계 근거 약함 · 할 일: 팔지 않고 보유 유지, 새로 넣을 돈이 있을 때만 분할 매수"},
    "STRONG_BUY":    {"ev": "2011~ 독립 사건 8회 중 7회 · 1998~ 13회 중 7회", "pUp15": 88,
                      "tag": "★★★ 투매 구간 매수 (아무 날 46%) · 실패 2022-05 · 2001·2008 약세장 5회 모두 실패 · 할 일: 팔지 않고 보유 유지, 새로 넣을 돈이 있을 때만 분할 매수 · 방어 모드 중엔 주식 50% 유지"},
    "BUY":           {"tag": "참고 — 2011~ 사건 16회 12M+15% 56% (아무 날 46%), 차이 작음 · 현 포지션 유지"},
    "WATCH":         {"tag": "관망 (검증 수치 없음)"},
    "NEUTRAL":       {"tag": "중립"},
    "CAUTION":       {"tag": "매도 등급은 운영 제외 — 중립과 같이 취급"},
    "WARNING":       {"tag": "매도 등급은 운영 제외 — 중립과 같이 취급"},
    "STRONG_SELL":   {"tag": "매도 등급은 운영 제외 — 중립과 같이 취급"},
    "CRASH_WARNING": {"tag": "매도 등급은 운영 제외 — 중립과 같이 취급"},
}

# 알림 기준 등급: 매도 등급(운영 제외)은 NEUTRAL로 묶어 그 사이 변화로는 알림을 보내지 않음 (2026-11-03)
SELL_LEVELS = ("CAUTION", "WARNING", "STRONG_SELL", "CRASH_WARNING")


# 즉시 알림은 행동 신호(STRONG_BUY·CRASH_BUY 진입·이탈)만. 그 밖의 등급 변화(WATCH·BUY·매도 등급)는
# 단기 저장소가 하루 한 번 '참고 요약'으로 묶어 보냄 (2026-11-13, 11/2~11/10 알림 8건 중 7건이 참고 등급이었음)
ACTION_LEVELS = ("STRONG_BUY", "CRASH_BUY")


def alert_level(level):
    return level if level in ACTION_LEVELS else "BASE"

LEVEL_EMOJI = {
    "CRASH_BUY": "🟢🟢🟢", "STRONG_BUY": "🟢🟢", "BUY": "🟢",
    "WATCH": "⚪", "NEUTRAL": "⚪", "CAUTION": "⚪",
    "WARNING": "⚪", "STRONG_SELL": "⚪", "CRASH_WARNING": "⚪",
}


# ════════════════════════════════════════════════════════════════
# 근접도 + LATE_CYCLE 전환 감시 (2026-10-28)
# ════════════════════════════════════════════════════════════════

BUY_LEVELS_ASC = [("WATCH", 1.5), ("BUY", 4.0), ("STRONG_BUY", 8.0), ("CRASH_BUY", 13.0)]
LATE_HY, LATE_YC = 350.0, 0.3            # classify_regime 의 LATE_CYCLE 조건
LATE_NEAR_HY, LATE_NEAR_YC = 330.0, 0.4  # 근접 판정 (두 조건 모두 경계 근처)
# 임박 해제는 진입보다 느슨하게: 경계(330·0.4) 왕복으로 2주에 7번 바뀌던 문제 (2026-11-13). 표시용, 미검증 수치. 점수 계산과 무관
LATE_EXIT_HY, LATE_EXIT_YC = 320.0, 0.45


def compute_proximity(signal):
    """다음 매수 등급까지 남은 점수 + 게이트에 막혔는지"""
    score = signal["score"]
    nxt = next(((n, t) for n, t in BUY_LEVELS_ASC if score < t), None)
    g = signal["gates"]
    capped = None
    if signal.get("score_raw", score) >= 8 and score < 8:
        capped = f"점수는 STRONG_BUY 수준이나 패닉 조건 {g.get('buyPanic', 0)}/4 (2개 필요) 또는 Mid-Decline 게이트로 제한"
    return {
        "next_level": nxt[0] if nxt else None,
        "next_threshold": nxt[1] if nxt else None,
        "gap": round(nxt[1] - score, 2) if nxt else None,
        "capped": capped,
    }


def compute_late_cycle(d, signal, prev_status=None):
    hy = d.get("hySpread", {}).get("value")
    yc = d.get("yieldCurve", {}).get("tenMinus2y")
    active = signal["gates"]["regime"]["regime"] == "LATE_CYCLE"
    near = (hy is not None and yc is not None and hy >= LATE_NEAR_HY and yc <= LATE_NEAR_YC)
    if (not near and hy is not None and yc is not None and prev_status in ("NEAR", "ACTIVE")
            and hy >= LATE_EXIT_HY and yc <= LATE_EXIT_YC):
        near = True   # 이미 임박 상태면 해제 기준(320·0.45)을 벗어날 때까지 유지
    if hy is None or yc is None:
        status = "UNKNOWN"   # FRED 결측: '해소'로 오판하지 않고 판정 보류 (2026-11-03)
    else:
        status = "ACTIVE" if active else ("NEAR" if near else "NONE")
    return {
        "status": status,
        "hy": round(hy) if hy is not None else None, "hy_threshold": LATE_HY,
        "yc": round(yc, 2) if yc is not None else None, "yc_threshold": LATE_YC,
        "desc": "LATE_CYCLE: HY 350bp 이상 그리고 2s10s 0.3% 미만 → 매도 가중치 1.10x, 매수 0.95x",
    }


def format_late_cycle_message(lc, prev_status):
    head = {"ACTIVE": "🟠 <b>국면 전환: LATE_CYCLE 진입</b>",
            "NEAR": "🟡 <b>LATE_CYCLE 전환 임박</b>",
            "NONE": "⚪ <b>LATE_CYCLE 경계 해소</b>"}[lc["status"]]
    return (f"{head}\n"
            f"HY {lc['hy']}bp (기준 {lc['hy_threshold']:.0f}) · 2s10s {lc['yc']:+.2f}% (기준 {lc['yc_threshold']:.1f})\n"
            f"<i>{html.escape(lc['desc'])}</i>\n"
            f"이전 상태: {prev_status or '-'}\n"
            f"※ 국면 변화는 점수 가중치 변화일 뿐 매도 신호가 아님")


def format_alert(signal, d, prev_level=None):
    level = signal["level"]
    emoji = LEVEL_EMOJI.get(level, "⚪")
    prob = PROB_TABLE.get(level, {})
    gates = signal["gates"]
    
    E = html.escape   # 텔레그램 HTML: 동적 문자열은 모두 이스케이프 (2026-11-03)
    msg = f"{emoji} <b>{E(level)}</b>\n"
    if d.get("asof"):
        msg += f"📅 {E(str(d['asof']))} 종가 기준{' · F&amp;G 잠정' if fg_is_provisional(d) else ''}\n"
    msg += f"점수: {signal['score']:+.2f} | 국면: {E(str(gates['regime']['regime']))}\n"
    
    if prev_level and prev_level != level:
        msg += f"\n🚨 <b>신호 변경: {E(str(prev_level))} → {E(level)}</b>\n"
    
    if prob.get("pUp15"):
        msg += f"\n📊 12M 내 +15% 달성: <b>{prob['pUp15']}%</b> ({E(prob['ev'])})\n"
    if prob.get("tag"):
        msg += f"<i>{E(prob['tag'])}</i>\n"
    if level in ACTION_LEVELS and fg_is_provisional(d):
        msg += "<i>⚠️ F&amp;G 잠정값 기준 — 다음 실행에서 고친 F&amp;G로 다시 판정하고, 결과가 다르면 정정 알림</i>\n"

    prox = compute_proximity(signal)
    if prox["next_level"] in ("STRONG_BUY", "CRASH_BUY") and prox["gap"] is not None and prox["gap"] <= 1.0:
        msg += f"\n🎯 <b>{prox['next_level']}까지 {prox['gap']:.1f}점</b> (현재 {signal['score']:+.1f} / 기준 {prox['next_threshold']:.0f})\n"
    if prox["capped"]:
        msg += f"<i>⚠️ {E(prox['capped'])}</i>\n"
    
    sp = d.get("sp500", {})
    vix = d.get("vix", {})
    fg = d.get("fearGreed", {})
    hy = d.get("hySpread", {})
    yc = d.get("yieldCurve", {})
    
    msg += "\n<b>📈 핵심 지표:</b>\n"
    if sp.get("current"):
        avg_dd = signal['derived'].get('avg_dd')
        ma_dist_str = ""
        if sp.get("ma200"):
            ma_dist = (sp['current']/sp['ma200']-1)*100
            ma_dist_str = f", MA200 {ma_dist:+.1f}%"
        dd_str = f", DD {avg_dd:+.1f}%" if avg_dd is not None else ""
        msg += f"• S&amp;P 500: {sp['current']:.0f}{ma_dist_str}{dd_str}\n"
    if vix.get("current"):
        v3m = vix.get("value3mAgo")
        if v3m and v3m > 0:
            slope = (vix["current"] - v3m) / v3m * 100
            msg += f"• VIX: {vix['current']:.1f} (slope {slope:+.0f}%)\n"
        else:
            msg += f"• VIX: {vix['current']:.1f}\n"
    if fg.get("value"):
        msg += f"• F&amp;G: {fg['value']} (1M {fg.get('change1m', 0):+d})\n"
    if hy.get("value"):
        msg += f"• HY: {hy['value']:.0f}bp (ROC {hy.get('roc6m', 0):+.0f}%)\n"
    if yc.get("tenMinus2y") is not None:
        msg += f"• 2y/10y: {yc['tenMinus2y']:+.2f}%\n"
    if d.get("rsi", {}).get("weekly"):
        msg += f"• RSI(W): {d['rsi']['weekly']:.1f}\n"
    
    if gates["regime"]:
        msg += f"\n🌐 <b>{E(gates['regime']['label'])}</b>\n<i>{E(gates['regime']['desc'])}</i>\n"
    
    if gates["momentum"]:
        if gates["momentum"]["deterioration"]:
            msg += f"\n📉 악화 추세: {E(' · '.join(gates['momentum']['deteriorationFactors']))}\n"
        if gates["momentum"]["recovery"]:
            msg += f"\n📈 개선 추세: {E(' · '.join(gates['momentum']['recoveryFactors']))}\n"
    
    if gates["midDecline"] and gates["midDecline"]["triggered"]:
        msg += f"\n⚠️ <b>Mid-Decline 함정 — 매수 신호 강등</b>\n"
        msg += f"<i>{E(' · '.join(gates['midDecline']['factors']))}</i>\n"
    
    # 매도 confirmation 표시는 v14에서 제거 (매도 등급 운영 제외, 2026-11-03)
    if gates["buyChecks"]:
        msg += f"\n🟢 매수 패닉 ({gates['buyPanic']}/4): "
        msg += E(", ".join([str(c[0]) for c in gates["buyChecks"]])) + "\n"
    
    msg += f"\n📅 {kst_now_str()} KST"
    return msg


def send_telegram(message):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ Telegram 미설정. 메시지 출력만:\n")
        print(message)
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TG_CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            print("✓ Telegram 전송 성공")
            return True
        print(f"❌ Telegram 실패: {r.text}")
        return False
    except Exception as e:
        print(f"❌ Telegram 오류: {e}")
        return False


# ════════════════════════════════════════════════════════════════
# 6. Main
# ════════════════════════════════════════════════════════════════

def load_previous_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {}


def save_state(state):
    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def export_data_json(d, signal, lc=None, confirmed=None):
    """PWA용 data.json — 14개 입력값 형태"""
    sp = d.get("sp500", {})
    nq = d.get("nasdaq", {})
    vix = d.get("vix", {})
    fg = d.get("fearGreed", {})
    hy = d.get("hySpread", {})
    yc = d.get("yieldCurve", {})
    
    def safe(v, prec=0):
        if v is None: return None
        return round(v, prec) if prec > 0 else round(v)
    
    export = {
        "timestamp": utc_now_iso(),
        "level": signal["level"],
        "score": signal["score"],
        "regime": signal["gates"]["regime"]["regime"],
        "spx": safe(sp.get("current")),
        "spx_high": safe(sp.get("high52w")),
        "spx_ma200": safe(sp.get("ma200")),
        # 나스닥 종합(^IXIC). v8 원설계·재현이 IXIC 기준이라 지수는 그대로 두고 키 이름만 실제에 맞춤 (2026-10-29).
        # 나스닥100(^NDX)은 단기 저장소 short_term.ndx_dd·trend_defense에 있음.
        "ixic": safe(nq.get("current")),
        "ixic_high": safe(nq.get("high52w")),
        "vix": safe(vix.get("current"), 1),
        "vix_3m": safe(vix.get("avg3m"), 1),
        "vix_3m_ago": safe(vix.get("value3mAgo"), 1),
        "fg": fg.get("value"),
        "fg_1m_ago": fg.get("value1mAgo"),
        "rsi_w": safe(d.get("rsi", {}).get("weekly"), 1),
        "hy": safe(hy.get("value")),
        "hy_6m_ago": safe(hy.get("value6mAgo")),
        "yc": safe(yc.get("tenMinus2y"), 2),
        "missing": [name for k, name in (("nasdaq", "나스닥 종합"), ("yieldCurve", "2s10s"), ("hySpread", "HY"),
                                       ("fearGreed", "F&G"), ("rsi", "RSI")) if k not in d],
        "intraday_excluded": is_intraday_now(),
        "proximity": compute_proximity(signal),
        "late_cycle": lc if lc is not None else compute_late_cycle(d, signal),
        # 장 마감 직후(아침 KST) 실행의 CNN 값은 다음 날 확정값과 다를 수 있음 (2026-11-11 점검: 8일 중 5일 2점 이상 차이)
        "asof": str(d.get("asof")) if d.get("asof") else None,
        "fg_date": str((d.get("fearGreed") or {}).get("date")) if (d.get("fearGreed") or {}).get("date") else None,
        "fg_provisional": fg_is_provisional(d),
        "confirmed": confirmed,
        "fg_debug": FG_DEBUG or None,
    }
    
    Path("data.json").write_text(json.dumps(export, indent=2, default=str))
    print(f"  ✓ data.json 저장됨 (PWA용)")


def fg_is_provisional(d):
    """판정에 쓴 F&G 점이 판정 종가일 점이고 아직 고쳐지기 전이면 잠정.
    CNN이 전일 점을 고치는 정확한 시각은 미확인 → 다음 날 뉴욕 개장(09:30) 이후 실행만 확정으로 본다
    (2026-12-01 뉴욕 02:40 실행에서 전일 점이 아직 잠정값과 같았음)."""
    fg = d.get("fearGreed") or {}
    return fg.get("date") is not None and fg.get("date") == d.get("asof") and not fg_revised_window()


def fg_revised_window():
    now = datetime.now(NY)
    return is_intraday_now() and (now.hour, now.minute) >= (9, 30)


def fg_is_revised_same_day(d):
    """뉴욕 장중(개장 후) 실행: 본 판정 자체가 고친 F&G로 낸 확정 판정"""
    fg = d.get("fearGreed") or {}
    return fg.get("date") is not None and fg.get("date") == d.get("asof") and fg_revised_window()


def compute_confirmed(d):
    """직전 종가일을 같은 원자료 + 고친 F&G로 다시 판정. 실패해도 본 판정에는 영향 없음"""
    global AS_OF
    target = d.get("prev_close")
    if target is None:
        return None
    try:
        AS_OF = target
        print(f"\n🔁 확정 재판정: {target} 종가 (고친 F&G 사용)")
        d2 = collect_data()
        if "sp500" not in d2 or "vix" not in d2 or d2.get("asof") != target:
            print(f"   재판정 생략: 데이터 부족 또는 기준일 불일치 ({d2.get('asof')})")
            return None
        sig2 = compute_v8(d2)
        fg2 = d2.get("fearGreed") or {}
        out = {"date": str(target), "level": sig2["level"], "score": sig2["score"],
               "fg": fg2.get("value"), "fg_date": str(fg2.get("date")) if fg2.get("date") else None}
        print(f"   ⇒ {out['level']} {out['score']:+.2f} (F&G {out['fg']})")
        return out
    except Exception as e:
        print(f"⚠️ 확정 재판정 실패(무시하고 계속): {type(e).__name__}: {e}")
        return None
    finally:
        AS_OF = None


def format_correction(conf, prov, today=None):
    E = html.escape
    up = alert_level(conf["level"]) != "BASE"
    head = "🟢🟢 <b>v8 확정 재판정: 행동 신호 발생</b>" if up else "↩️ <b>v8 확정 재판정: 행동 신호 취소</b>"
    msg = f"{head}\n📅 {E(conf['date'])} 종가 기준\n\n"
    msg += f"잠정(장 마감 직후 F&amp;G): <b>{E(str(prov.get('level')))}</b> {prov.get('score', 0):+.2f} · F&amp;G {E(str(prov.get('fg')))}\n"
    msg += f"확정(고친 F&amp;G): <b>{E(conf['level'])}</b> {conf['score']:+.2f} · F&amp;G {E(str(conf['fg']))}\n"
    prob = PROB_TABLE.get(conf["level"], {})
    if up and prob.get("tag"):
        msg += f"\n<i>{E(prob['tag'])}</i>\n"
    if today:   # 같은 실행의 오늘 잠정 판정이 확정 판정과 행동 등급이 다르면 한 메시지로 함께 알림
        tl, tdate = today
        state = "행동 신호 구간" if alert_level(tl) != "BASE" else "행동 신호 아님"
        msg += f"\n📍 오늘 {E(str(tdate))} 종가 잠정 판정: <b>{E(tl)}</b> ({state}, F&amp;G 잠정 — 다음 실행에서 다시 확인)\n"
    msg += "\n<i>CNN이 F&amp;G를 다음 날 고쳐 써서 생긴 차이. 백테스트는 고친 값 기준이므로 확정 판정을 따름.</i>"
    msg += f"\n📅 {kst_now_str()} KST"
    return msg


def format_skipped(conf, today_level, today_date):
    """판정 없이 지나간 종가일을 다시 판정했더니 행동 신호였을 때 (2026-12-21)"""
    E = html.escape
    msg = f"🟢🟢 <b>v8 건너뛴 종가 재판정: 행동 신호였음</b>\n📅 {E(conf['date'])} 종가 기준 <b>{E(conf['level'])}</b> {conf['score']:+.2f} · F&amp;G {E(str(conf['fg']))}\n"
    msg += "그날 실행이 이 종가를 건너뛰어 알림이 없었음\n"
    prob = PROB_TABLE.get(conf["level"], {})
    if prob.get("tag"):
        msg += f"\n<i>{E(prob['tag'])}</i>\n"
    msg += f"\n📍 현재 {E(str(today_date))} 종가 판정: <b>{E(today_level)}</b> (행동 신호 아님)"
    msg += f"\n📅 {kst_now_str()} KST"
    return msg


def fail_exit(reason):
    """실패를 조용히 넘기지 않음: 텔레그램 경고 + exit 1 (Actions 실패 메일도 발송됨)"""
    try:
        send_telegram(f"⚠️ <b>장기 v8 실행 실패</b>\n{html.escape(reason)}\n"
                      f"data.json이 갱신되지 않았습니다. 앱 신호는 마지막 성공 값입니다.\n📅 {kst_now_str()} KST")
    except Exception:
        pass
    sys.exit(1)


def main():
    print(f"🚀 v8-fast 자동화 시작 — {datetime.now()}\n")
    
    # 환경변수 확인
    print("🔑 환경변수 체크:")
    print(f"   FRED_API_KEY: {'✓ 설정됨' if FRED_API_KEY else '❌ 없음'}")
    print(f"   TELEGRAM_BOT_TOKEN: {'✓ 설정됨' if TG_BOT_TOKEN else '❌ 없음'}")
    print(f"   TELEGRAM_CHAT_ID: {'✓ 설정됨' if TG_CHAT_ID else '❌ 없음'}")
    print()
    
    if not FRED_API_KEY:
        print("⚠️ FRED_API_KEY가 없습니다. GitHub Secrets에 등록하세요.")
        print("   Settings → Secrets and variables → Actions → New repository secret")
        fail_exit("FRED_API_KEY 시크릿 없음")
    
    try:
        d = collect_data()
    except Exception as e:
        print(f"❌ 데이터 수집 중 예외 발생: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        fail_exit(f"데이터 수집 예외: {type(e).__name__}")
    
    if "sp500" not in d or "vix" not in d:
        print("❌ 핵심 데이터 수집 실패 (SPX 또는 VIX 누락)")
        print("   Yahoo Finance 일시 장애 가능. 30분 후 재시도 권장.")
        fail_exit("SPX 또는 VIX 수집 실패 (Yahoo 장애 가능)")
    
    print()
    
    try:
        signal = compute_v8(d)
    except Exception as e:
        print(f"❌ 신호 계산 중 예외 발생: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        fail_exit(f"신호 계산 예외: {type(e).__name__}")
    
    print(f"🎯 {signal['level']}")
    print(f"   점수: {signal['score']:+.2f}")
    print(f"   국면: {signal['gates']['regime']['regime']}")
    print(f"   매도 conf: {signal['gates']['sellConf']}/5")
    print(f"   매수 패닉: {signal['gates']['buyPanic']}/4")
    if signal['gates']['midDecline'] and signal['gates']['midDecline']['triggered']:
        print(f"   ⚠️ Mid-Decline 감지!")
    
    try:
        prev_state = load_previous_state()
    except Exception as e:
        print(f"⚠️ 상태 파일 읽기 실패 → 빈 상태로 진행: {e}")
        prev_state = {}
    prev_level = prev_state.get("level")
    # 마지막으로 '알림이 실제로 전송된' 등급. 전송 성공 시에만 갱신 → 실패하면 다음 실행에 재시도 (2026-11-03)
    level_notified = prev_state.get("level_notified", prev_level)
    level_notified = alert_level(level_notified) if level_notified else None   # 옛 상태값(NEUTRAL 등)은 BASE로 읽음
    if level_notified is None:
        level_notified = "BASE"   # 첫 실행: 행동 등급이면 알림, 아니면 기준만 기록
    cur_alert = alert_level(signal["level"])

    # 확정 재판정 (2026-12-01): 직전 종가의 잠정 판정과 행동 등급이 다르면 정정 알림 1회
    prov_levels = dict(prev_state.get("prov_levels") or {})   # {종가일: {level, score, fg}} 잠정 판정 기록
    corrected = dict(prev_state.get("corrected") or {})       # {종가일: 정정 알림 보낸 행동 등급}
    if fg_is_revised_same_day(d):
        # 저녁(뉴욕 장중) 실행: 본 판정이 곧 직전 종가의 확정 판정 → 재판정 없이 아침 잠정 판정과 비교
        fg_now = d.get("fearGreed") or {}
        confirmed = {"date": str(d["asof"]), "level": signal["level"], "score": signal["score"],
                     "fg": fg_now.get("value"), "fg_date": str(fg_now.get("date"))}
        print(f"\n🔁 확정 판정(장중 실행, 고친 F&G): {confirmed['date']} ⇒ {confirmed['level']}")
    else:
        confirmed = compute_confirmed(d)
    if confirmed:
        cd = confirmed["date"]
        prov = prov_levels.get(cd)
        conf_cls = alert_level(confirmed["level"])
        if prov is None:
            print(f"   잠정 판정 기록 없음({cd}) → 비교 생략")
        elif alert_level(prov.get("level")) == conf_cls:
            print(f"   잠정 {prov.get('level')} ↔ 확정 {confirmed['level']}: 행동 등급 같음")
        elif corrected.get(cd) == conf_cls:
            print(f"   {cd} 정정 알림 이미 보냄")
        else:
            print(f"\n📢 정정 알림: {cd} 잠정 {prov.get('level')} → 확정 {confirmed['level']}")
            same = confirmed["date"] == str(d.get("asof"))
            today = (signal["level"], d.get("asof")) if (cur_alert != conf_cls and not same) else None
            if send_telegram(format_correction(confirmed, prov, today)):
                corrected[cd] = conf_cls
                level_notified = cur_alert   # 오늘 판정까지 이 메시지에 담았으므로 별도 알림 생략
    
    # 건너뛴 종가 재판정 (2026-12-21): 직전 종가일이 한 번도 판정되지 않았으면 다시 판정해 행동 신호였는지 확인
    #   12/16 아침 실행 3회가 12/15 종가 없이 12/14 값으로 판정한 사례. 전송 성공(또는 알림 불필요) 시에만 판정 완료로 기록
    judged = [str(x) for x in (prev_state.get("judged") or [])]
    skipped_info = prev_state.get("last_skipped")
    skip_target = str(d["prev_close"]) if d.get("prev_close") else None
    if judged and skip_target and skip_target not in judged and skip_target > min(judged):
        sk = confirmed if (confirmed and confirmed["date"] == skip_target) else compute_confirmed(d)
        if sk is None:
            print(f"   건너뛴 종가 {skip_target}: 재판정 불가 → 다음 실행에 재시도")
        else:
            sk_cls = alert_level(sk["level"])
            print(f"\n🔁 건너뛴 종가 재판정: {skip_target} ⇒ {sk['level']} {sk['score']:+.2f}")
            skipped_info = {"date": skip_target, "level": sk["level"], "score": sk["score"], "fg": sk.get("fg")}
            # 직전·현재가 행동 등급이면 진입·이탈 즉시 알림이 같은 내용을 전하므로 생략
            if sk_cls != "BASE" and level_notified == "BASE" and cur_alert == "BASE" and corrected.get(skip_target) != sk_cls:
                print(f"📢 건너뛴 종가 알림: {skip_target} {sk['level']}")
                if send_telegram(format_skipped(sk, signal["level"], d.get("asof"))):
                    corrected[skip_target] = sk_cls
                    judged.append(skip_target)
            else:
                judged.append(skip_target)
    if d.get("asof"):
        judged.append(str(d["asof"]))
    judged = sorted(set(judged))[-10:]

    should_alert = False
    if ALERT_ON_LEVEL_CHANGE and level_notified != cur_alert:
        should_alert = True
        print(f"\n📢 행동 등급 변경: {level_notified} → {cur_alert} (원 등급 {signal['level']})")
    if ALERT_ON_DAILY_REPORT:
        should_alert = True
    
    if should_alert:
        try:
            msg = format_alert(signal, d, prev_level)
            if send_telegram(msg):
                level_notified = cur_alert
        except Exception as e:
            print(f"⚠️ 알림 전송 중 오류: {type(e).__name__}: {e}")
    else:
        print(f"\n⏭️ 즉시 알림 없음 (행동 등급 변화 없음: {level_notified}, 현재 {signal['level']} — 참고 등급은 하루 요약으로)")
    
    # LATE_CYCLE: 텔레그램 즉시 알림 없음 (참고 표시) → 단기 저장소의 하루 요약에 포함 (2026-11-13)
    lc = compute_late_cycle(d, signal, prev_state.get("late_cycle_status"))
    print(f"   LATE_CYCLE 감시: {lc['status']} (HY {lc['hy']}, 2s10s {lc['yc']}, 이전 {prev_state.get('late_cycle_status')})")

    # 보조 입력 결측 알림 (F&G·HY 등 실패 시 해당 점수 0으로 계산됨) — 결측 구성이 바뀔 때만 1회
    missing = [name for k, name in (("nasdaq", "나스닥 종합"), ("yieldCurve", "2s10s"), ("hySpread", "HY"),
                                     ("fearGreed", "F&G"), ("rsi", "RSI")) if k not in d]
    missing_notified = prev_state.get("missing_notified", [])
    if missing != missing_notified:
        text = (f"⚠️ <b>v8 입력 결측</b>: {html.escape(', '.join(missing))}\n해당 지표 점수 0으로 계산 중 — 신호 신뢰도 낮음"
                if missing else "✅ <b>v8 입력 결측 해소</b> — 모든 지표 정상 수집")
        if send_telegram(text + f"\n📅 {kst_now_str()} KST"):
            missing_notified = missing

    if d.get("asof") and fg_is_provisional(d):
        prov_levels[str(d["asof"])] = {"level": signal["level"], "score": signal["score"],
                                       "fg": (d.get("fearGreed") or {}).get("value")}
    prov_levels = dict(sorted(prov_levels.items())[-10:])
    corrected = dict(sorted(corrected.items())[-10:])
    try:
        save_state({
            "missing_notified": missing_notified,
            "level": signal["level"], "level_notified": level_notified, "score": signal["score"],
            "regime": signal["gates"]["regime"]["regime"],
            # 판정 보류(UNKNOWN)면 이전 상태를 유지해 이력 기준이 끊기지 않게 함
            "late_cycle_status": lc["status"] if lc["status"] != "UNKNOWN" else prev_state.get("late_cycle_status"),
            "prov_levels": prov_levels,
            "corrected": corrected,
            "judged": judged,
            "last_skipped": skipped_info,
            "timestamp": utc_now_iso(),
        })
    except Exception as e:
        print(f"⚠️ 상태 저장 오류: {type(e).__name__}: {e}")
    
    # PWA용 data.json 저장 — 실패를 조용히 넘기지 않음 (2026-11-03)
    try:
        export_data_json(d, signal, lc, confirmed)
    except Exception as e:
        print(f"❌ data.json 저장 오류: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        fail_exit(f"data.json 저장 실패: {type(e).__name__}: {e}")
    
    print("\n✅ 완료")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 예상치 못한 오류: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        fail_exit(f"예상치 못한 오류: {type(e).__name__}: {e}")