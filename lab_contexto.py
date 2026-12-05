import asyncio
import json
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import websockets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_lab_contexto")

DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
SYMBOLS = [
    "R_10", "R_25", "R_50", "R_75", "R_100",
    "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V",
]

DAYS_HISTORY = int(os.getenv("DAYS_HISTORY", "30"))
TARGET_PAYOUT = max(1.55, float(os.getenv("TARGET_PAYOUT", "1.60")))
APPS_SCRIPT_URL = os.getenv("APPS_SCRIPT_URL", "")
APPS_SCRIPT_SECRET = os.getenv("APPS_SCRIPT_SECRET", "")
CCS_TZ = timezone(timedelta(hours=-4))


# ============================================================
# INDICADORES VECTORIZADOS Y RÁPIDOS (1m, 5m y 15m)
# ============================================================
def ema(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return out
    alpha = 2.0 / (period + 1)
    out[period - 1] = np.mean(arr[:period])
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def sma(arr: np.ndarray, period: int) -> np.ndarray:
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return out
    csum = np.cumsum(np.insert(np.nan_to_num(arr, nan=0.0), 0, 0.0))
    out[period - 1:] = (csum[period:] - csum[:-period]) / period
    return out


def rsi_series(closes: np.ndarray, period: int = 14) -> np.ndarray:
    out = np.full(len(closes), np.nan)
    if len(closes) <= period:
        return out
    diffs = np.diff(closes)
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)
    avg_g = np.mean(gains[:period])
    avg_l = np.mean(losses[:period])
    out[period] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period, len(diffs)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out[i + 1] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def atr_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    out = np.full(n, np.nan)
    if n <= period:
        return out
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    tr[1:] = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    out[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def adx_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    out = np.full(n, np.nan)
    if n <= period * 2:
        return out
    up = np.diff(highs)
    dn = -np.diff(lows)
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    tr_s = np.mean(tr[:period])
    p_s = np.mean(plus_dm[:period])
    m_s = np.mean(minus_dm[:period])
    dx = np.full(n - 1, np.nan)
    for i in range(period, n - 1):
        tr_s = tr_s - tr_s / period + tr[i]
        p_s = p_s - p_s / period + plus_dm[i]
        m_s = m_s - m_s / period + minus_dm[i]
        if tr_s > 0:
            pdi = 100.0 * p_s / tr_s
            mdi = 100.0 * m_s / tr_s
            denom = pdi + mdi
            dx[i] = 100.0 * abs(pdi - mdi) / denom if denom > 0 else 0.0
    start = period * 2
    valid = dx[period:start]
    adx_val = np.nanmean(valid) if np.any(~np.isnan(valid)) else 0.0
    out[start] = adx_val
    for i in range(start, n - 1):
        if not np.isnan(dx[i]):
            adx_val = (adx_val * (period - 1) + dx[i]) / period
        out[i + 1] = adx_val
    return out


def bollinger(closes: np.ndarray, period: int = 20, num_std: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(closes)
    mid = np.full(n, np.nan)
    std = np.full(n, np.nan)
    if n < period:
        return mid, mid, mid
    csum = np.cumsum(np.insert(closes, 0, 0.0))
    csum2 = np.cumsum(np.insert(closes * closes, 0, 0.0))
    m = (csum[period:] - csum[:-period]) / period
    v = np.maximum((csum2[period:] - csum2[:-period]) / period - m * m, 0.0)
    s = np.sqrt(v)
    mid[period - 1:] = m
    std[period - 1:] = s
    return mid + num_std * std, mid, mid - num_std * std


def macd_series(closes: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    e_fast = ema(closes, fast)
    e_slow = ema(closes, slow)
    line = e_fast - e_slow
    sig = np.full(len(closes), np.nan)
    valid_idx = np.where(~np.isnan(line))[0]
    if len(valid_idx) >= signal:
        start = valid_idx[0]
        sig[start:] = ema(line[start:], signal)
    hist = line - sig
    return line, sig, hist


def stochastic_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, k_period: int = 14, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    n = len(closes)
    k = np.full(n, np.nan)
    for i in range(k_period - 1, n):
        hh = np.max(highs[i - k_period + 1:i + 1])
        ll = np.min(lows[i - k_period + 1:i + 1])
        k[i] = 50.0 if hh == ll else 100.0 * (closes[i] - ll) / (hh - ll)
    d = sma(k, d_period)
    return k, d


def supertrend_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
    """Devuelve +1 (alcista) o -1 (bajista) para cada vela."""
    n = len(closes)
    atr = atr_series(highs, lows, closes, period)
    hl2 = (highs + lows) / 2.0
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    direction = np.zeros(n, dtype=np.int8)
    final_u = np.copy(upper)
    final_l = np.copy(lower)
    for i in range(period, n):
        if np.isnan(atr[i]) or np.isnan(atr[i - 1]):
            continue
        final_u[i] = upper[i] if (upper[i] < final_u[i - 1] or closes[i - 1] > final_u[i - 1]) else final_u[i - 1]
        final_l[i] = lower[i] if (lower[i] > final_l[i - 1] or closes[i - 1] < final_l[i - 1]) else final_l[i - 1]
        prev_dir = direction[i - 1] if direction[i - 1] != 0 else 1
        if prev_dir == 1:
            direction[i] = -1 if closes[i] < final_l[i] else 1
        else:
            direction[i] = 1 if closes[i] > final_u[i] else -1
    return direction


def rolling_max_prev(arr: np.ndarray, window: int) -> np.ndarray:
    """Máximo de las `window` velas ANTERIORES a i (sin incluir i)."""
    n = len(arr)
    out = np.full(n, np.nan)
    if n <= window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(arr[:-1], window)
    out[window:] = np.max(win, axis=1)
    return out


def rolling_min_prev(arr: np.ndarray, window: int) -> np.ndarray:
    """Mínimo de las `window` velas ANTERIORES a i (sin incluir i)."""
    n = len(arr)
    out = np.full(n, np.nan)
    if n <= window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(arr[:-1], window)
    out[window:] = np.min(win, axis=1)
    return out


def build_htf_trend_5m(epochs: np.ndarray, closes: np.ndarray) -> np.ndarray:
    """Construye tendencia real de 5m sin lookahead: +1 alcista (EMA20 > EMA50 en 5m), -1 bajista."""
    n = len(closes)
    trend_1m = np.zeros(n, dtype=np.int8)
    buckets = epochs // 300
    c5 = []
    b_ends = []
    for i in range(n):
        if i == n - 1 or buckets[i + 1] != buckets[i]:
            c5.append(closes[i])
            b_ends.append(i)
    c5_arr = np.array(c5, dtype=float)
    e20 = ema(c5_arr, 20)
    e50 = ema(c5_arr, 50)
    cur_trend = 0
    end_ptr = 0
    for i in range(n):
        while end_ptr < len(b_ends) and b_ends[end_ptr] < i:
            if not np.isnan(e50[end_ptr]):
                cur_trend = 1 if e20[end_ptr] > e50[end_ptr] else -1
            end_ptr += 1
        trend_1m[i] = cur_trend
    return trend_1m


def build_htf_zones_15m(epochs: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Máximo y mínimo de las últimas 8 velas cerradas de 15m (2 horas de estructura S/R sin lookahead)."""
    n = len(highs)
    res_1m = np.full(n, np.nan)
    sup_1m = np.full(n, np.nan)
    buckets = epochs // 900
    h15, l15, b_ends = [], [], []
    cur_h, cur_l = highs[0], lows[0]
    for i in range(n):
        cur_h = max(cur_h, highs[i])
        cur_l = min(cur_l, lows[i])
        if i == n - 1 or buckets[i + 1] != buckets[i]:
            h15.append(cur_h)
            l15.append(cur_l)
            b_ends.append(i)
            if i + 1 < n:
                cur_h, cur_l = highs[i + 1], lows[i + 1]
    h15_arr = np.array(h15, dtype=float)
    l15_arr = np.array(l15, dtype=float)
    end_ptr = 0
    cur_res, cur_sup = np.nan, np.nan
    for i in range(n):
        while end_ptr < len(b_ends) and b_ends[end_ptr] < i:
            if end_ptr >= 8:
                cur_res = np.max(h15_arr[end_ptr - 8:end_ptr + 1])
                cur_sup = np.min(l15_arr[end_ptr - 8:end_ptr + 1])
            end_ptr += 1
        res_1m[i] = cur_res
        sup_1m[i] = cur_sup
    return res_1m, sup_1m


# ============================================================
# CLIENTE DERIV (CALIBRACIÓN REAL >= 1.55x + HISTÓRICO 30 DÍAS)
# ============================================================
async def ws_request(ws, payload: dict, req_id: int) -> dict:
    body = dict(payload)
    body["req_id"] = req_id
    await ws.send(json.dumps(body))
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=20.0)
        msg = json.loads(raw)
        if msg.get("req_id") == req_id:
            return msg


async def calibrate_live_barrier_pct(
    ws, symbol: str, target_payout: float, req_counter: List[int]
) -> Optional[Tuple[float, float]]:
    req_counter[0] += 1
    hist = await ws_request(
        ws,
        {
            "ticks_history": symbol,
            "adjust_start_time": 1,
            "count": 30,
            "end": "latest",
            "granularity": 60,
            "style": "candles",
        },
        req_counter[0],
    )
    candles = hist.get("candles", [])
    if not candles:
        return None

    spot = float(candles[-1]["close"])
    req_counter[0] += 1
    tick_resp = await ws_request(
        ws,
        {"ticks_history": symbol, "count": 1, "end": "latest", "style": "ticks"},
        req_counter[0],
    )
    pip_size = int(tick_resp.get("pip_size", 4))

    ranges = [float(c["high"]) - float(c["low"]) for c in candles[-14:]]
    atr_est = max(sum(ranges) / len(ranges), spot * 0.0001)

    low, high = atr_est * 0.25, atr_est * 4.0
    best_offset, best_ratio = None, None
    consec_errors = 0

    for _ in range(10):
        mid = round((low + high) / 2.0, pip_size)
        if mid <= 0:
            break
        barrier_str = f"+{mid:.{pip_size}f}"
        req_counter[0] += 1
        resp = await ws_request(
            ws,
            {
                "proposal": 1,
                "amount": 10.0,
                "basis": "stake",
                "contract_type": "ONETOUCH",
                "currency": "USD",
                "duration": 2,
                "duration_unit": "m",
                "underlying_symbol": symbol,
                "barrier": barrier_str,
            },
            req_counter[0],
        )
        if "error" in resp:
            consec_errors += 1
            msg = str(resp["error"].get("message", "")).lower()
            if "close" in msg or "small" in msg or "greater" in msg:
                low = mid * 1.15
            else:
                high = mid * 0.75
            if consec_errors >= 3:
                req_counter[0] += 1
                await ws_request(ws, {"ping": 1}, req_counter[0])
                consec_errors = 0
            continue

        consec_errors = 0
        prop = resp.get("proposal", {})
        ask = float(prop.get("ask_price", 10.0))
        payout = float(prop.get("payout", 0.0))
        if ask <= 0:
            continue
        ratio = (payout - ask) / ask

        # Garantizar mínimo 1.55:1 si es posible
        if best_ratio is None or abs(ratio - target_payout) < abs(best_ratio - target_payout):
            best_offset, best_ratio = mid, ratio
        if abs(ratio - target_payout) <= 0.03 and ratio >= 1.55:
            break
        if ratio < target_payout:
            low = mid
        else:
            high = mid

    if best_offset is None or best_ratio is None:
        return None
    return (best_offset / spot), best_ratio


async def fetch_historical_candles(ws, symbol: str, days: int, req_counter: List[int]) -> List[dict]:
    needed = days * 1440
    all_candles: List[dict] = []
    end_ts = "latest"
    while len(all_candles) < needed:
        batch = min(2000, needed - len(all_candles))
        req_counter[0] += 1
        resp = await ws_request(
            ws,
            {
                "ticks_history": symbol,
                "adjust_start_time": 1,
                "count": batch,
                "end": end_ts,
                "granularity": 60,
                "style": "candles",
            },
            req_counter[0],
        )
        chunk = resp.get("candles", [])
        if not chunk:
            break
        all_candles = chunk + all_candles
        end_ts = int(chunk[0]["epoch"]) - 1
        await asyncio.sleep(0.15)

    seen = set()
    unique = []
    for c in all_candles:
        ep = int(c["epoch"])
        if ep not in seen:
            seen.add(ep)
            unique.append(c)
    unique.sort(key=lambda x: int(x["epoch"]))
    return unique


# ============================================================
# 14 ESTRATEGIAS DE CONTEXTO (SMC, LIQUIDEZ, MTF E INDICADORES)
# ============================================================
def s1_liquidity_sweep(o, h, l, c, ind):
    """1. Barrido de Liquidez (Liquidity Sweep + Rechazo en 25 velas)."""
    sigs = []
    atr = ind["atr14"]
    hh25 = ind["hh25"]
    ll25 = ind["ll25"]
    for i in range(60, len(c) - 3):
        if np.isnan(atr[i]) or np.isnan(hh25[i]) or atr[i] <= 0:
            continue
        rng = h[i] - l[i]
        if rng < atr[i] * 0.8:
            continue
        # Barrido alcista falso (toma liquidez arriba y cierra debajo con mecha superior >= 45%)
        upper_wick = h[i] - max(o[i], c[i])
        lower_wick = min(o[i], c[i]) - l[i]
        if h[i] > hh25[i] and c[i] < hh25[i] and upper_wick / rng >= 0.45:
            sigs.append((i, "DOWN"))
        elif l[i] < ll25[i] and c[i] > ll25[i] and lower_wick / rng >= 0.45:
            sigs.append((i, "UP"))
    return sigs


def s2_liquidity_magnet(o, h, l, c, ind):
    """2. Imán de Liquidez (Equal Highs/Lows + Impulso MACD hacia la liquidez)."""
    sigs = []
    atr = ind["atr14"]
    hh20 = ind["hh20"]
    ll20 = ind["ll20"]
    hist = ind["macd_hist"]
    t5 = ind["trend5m"]
    for i in range(60, len(c) - 3):
        if np.isnan(atr[i]) or np.isnan(hist[i]) or atr[i] <= 0:
            continue
        dist_up = hh20[i] - c[i]
        dist_dn = c[i] - ll20[i]
        body = abs(c[i] - o[i])
        # Precio se acerca con fuerza a piscina de liquidez superior (entre 0.3 y 1.6 ATR)
        if t5[i] == 1 and 0.3 * atr[i] <= dist_up <= 1.6 * atr[i] and c[i] > o[i] and body > 0.7 * atr[i] and hist[i] > hist[i - 1] > 0:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and 0.3 * atr[i] <= dist_dn <= 1.6 * atr[i] and c[i] < o[i] and body > 0.7 * atr[i] and hist[i] < hist[i - 1] < 0:
            sigs.append((i, "DOWN"))
    return sigs


def s3_order_block_mitigation(o, h, l, c, ind):
    """3. Order Block (OB) Mitigación + Tendencia 5m."""
    sigs = []
    atr = ind["atr14"]
    t5 = ind["trend5m"]
    bull_ob = None  # (low, high, expire_idx)
    bear_ob = None
    for i in range(60, len(c) - 3):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        # Detectar nuevo OB: vela contraria seguida de impulso > 1.6 ATR
        if c[i - 1] < o[i - 1] and (c[i] - o[i]) > 1.6 * atr[i]:
            bull_ob = (l[i - 1], h[i - 1], i + 25)
        elif c[i - 1] > o[i - 1] and (o[i] - c[i]) > 1.6 * atr[i]:
            bear_ob = (l[i - 1], h[i - 1], i + 25)

        if bull_ob and i <= bull_ob[2]:
            ob_l, ob_h, _ = bull_ob
            if t5[i] == 1 and l[i] <= ob_h and c[i] > ob_l and c[i] > o[i]:
                sigs.append((i, "UP"))
                bull_ob = None
        if bear_ob and i <= bear_ob[2]:
            ob_l, ob_h, _ = bear_ob
            if t5[i] == -1 and h[i] >= ob_l and c[i] < ob_h and c[i] < o[i]:
                sigs.append((i, "DOWN"))
                bear_ob = None
    return sigs


def s4_fvg_mitigation(o, h, l, c, ind):
    """4. Fair Value Gap (FVG / Imbalance) + Tendencia 5m."""
    sigs = []
    atr = ind["atr14"]
    t5 = ind["trend5m"]
    bull_fvg = None  # (gap_low, gap_high, expire_idx)
    bear_fvg = None
    for i in range(60, len(c) - 3):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        # FVG alcista: low[i] > high[i-2] con brecha >= 0.4 ATR
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) >= 0.4 * atr[i]:
            bull_fvg = (h[i - 2], l[i], i + 20)
        elif h[i] < l[i - 2] and (l[i - 2] - h[i]) >= 0.4 * atr[i]:
            bear_fvg = (h[i], l[i - 2], i + 20)

        if bull_fvg and i <= bull_fvg[2]:
            gl, gh, _ = bull_fvg
            if t5[i] == 1 and l[i] <= gh and c[i] > gl and c[i] > o[i]:
                sigs.append((i, "UP"))
                bull_fvg = None
        if bear_fvg and i <= bear_fvg[2]:
            gl, gh, _ = bear_fvg
            if t5[i] == -1 and h[i] >= gl and c[i] < gh and c[i] < o[i]:
                sigs.append((i, "DOWN"))
                bear_fvg = None
    return sigs


def s5_bos_mtf_adx(o, h, l, c, ind):
    """5. Ruptura de Estructura (BOS 15 velas) + Tendencia 5m + ADX > 25."""
    sigs = []
    t5 = ind["trend5m"]
    adx = ind["adx14"]
    hh15 = ind["hh15"]
    ll15 = ind["ll15"]
    atr = ind["atr14"]
    for i in range(60, len(c) - 3):
        if np.isnan(adx[i]) or np.isnan(hh15[i]) or np.isnan(atr[i]):
            continue
        if adx[i] < 25:
            continue
        body = abs(c[i] - o[i])
        if t5[i] == 1 and c[i] > hh15[i] and c[i - 1] <= hh15[i] and body >= 0.8 * atr[i]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < ll15[i] and c[i - 1] >= ll15[i] and body >= 0.8 * atr[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s6_volatility_squeeze(o, h, l, c, ind):
    """6. Squeeze de Volatilidad (BB 20,2 dentro de Keltner 20,1.5) + Explosión."""
    sigs = []
    bb_u, bb_m, bb_l = ind["bb20"]
    atr = ind["atr14"]
    t5 = ind["trend5m"]
    for i in range(60, len(c) - 3):
        if np.isnan(bb_u[i - 1]) or np.isnan(atr[i - 1]) or atr[i] <= 0:
            continue
        kc_u_prev = bb_m[i - 1] + 1.5 * atr[i - 1]
        kc_l_prev = bb_m[i - 1] - 1.5 * atr[i - 1]
        was_squeeze = (bb_u[i - 1] < kc_u_prev) and (bb_l[i - 1] > kc_l_prev)
        if not was_squeeze:
            continue
        body = abs(c[i] - o[i])
        if t5[i] == 1 and c[i] > bb_u[i] and body >= 1.0 * atr[i]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < bb_l[i] and body >= 1.0 * atr[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s7_mtf_macd_adx(o, h, l, c, ind):
    """7. Confluencia Multi-Timeframe (5m + 1m) + MACD + ADX > 25."""
    sigs = []
    t5 = ind["trend5m"]
    adx = ind["adx14"]
    m_line, m_sig, m_hist = ind["macd_line"], ind["macd_sig"], ind["macd_hist"]
    e20 = ind["ema20"]
    for i in range(60, len(c) - 3):
        if np.isnan(adx[i]) or np.isnan(m_hist[i - 1]) or np.isnan(e20[i]):
            continue
        if adx[i] < 25:
            continue
        if t5[i] == 1 and c[i] > e20[i] and m_line[i] > m_sig[i] and m_line[i - 1] <= m_sig[i - 1]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < e20[i] and m_line[i] < m_sig[i] and m_line[i - 1] >= m_sig[i - 1]:
            sigs.append((i, "DOWN"))
    return sigs


def s8_supertrend_ema200(o, h, l, c, ind):
    """8. SuperTrend (10,3) + EMA 200 + Pullback a EMA 20."""
    sigs = []
    st = ind["supertrend"]
    e200 = ind["ema200"]
    e20 = ind["ema20"]
    for i in range(205, len(c) - 3):
        if np.isnan(e200[i]) or np.isnan(e20[i]):
            continue
        if st[i] == 1 and c[i] > e200[i] and l[i] <= e20[i] and c[i] > e20[i] and c[i] > o[i]:
            sigs.append((i, "UP"))
        elif st[i] == -1 and c[i] < e200[i] and h[i] >= e20[i] and c[i] < e20[i] and c[i] < o[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s9_sr15m_rsi_divergence(o, h, l, c, ind):
    """9. Zonas S/R de 15m + Divergencia RSI(14) (Reversión)."""
    sigs = []
    res15, sup15 = ind["res15"], ind["sup15"]
    rsi = ind["rsi14"]
    atr = ind["atr14"]
    for i in range(130, len(c) - 3):
        if np.isnan(res15[i]) or np.isnan(rsi[i]) or np.isnan(atr[i]):
            continue
        # Zona resistencia 15m + divergencia bajista simple vs hace 5-12 velas
        if abs(h[i] - res15[i]) <= 0.6 * atr[i] and rsi[i] > 65 and c[i] < o[i]:
            prev_idx = i - 10 + int(np.argmax(h[i - 10:i - 2]))
            if h[i] >= h[prev_idx] and rsi[i] < rsi[prev_idx] - 3.0:
                sigs.append((i, "DOWN"))
        elif abs(l[i] - sup15[i]) <= 0.6 * atr[i] and rsi[i] < 35 and c[i] > o[i]:
            prev_idx = i - 10 + int(np.argmin(l[i - 10:i - 2]))
            if l[i] <= l[prev_idx] and rsi[i] > rsi[prev_idx] + 3.0:
                sigs.append((i, "UP"))
    return sigs


def s10_ichimoku_kumo(o, h, l, c, ind):
    """10. Ichimoku (Ruptura de Nube Kumo + Tenkan/Kijun)."""
    sigs = []
    tenkan = ind["tenkan"]
    kijun = ind["kijun"]
    span_a = ind["span_a"]
    span_b = ind["span_b"]
    for i in range(80, len(c) - 3):
        if np.isnan(span_b[i]) or np.isnan(kijun[i]):
            continue
        kumo_top = max(span_a[i], span_b[i])
        kumo_bot = min(span_a[i], span_b[i])
        prev_top = max(span_a[i - 1], span_b[i - 1])
        prev_bot = min(span_a[i - 1], span_b[i - 1])
        if c[i] > kumo_top and c[i - 1] <= prev_top and tenkan[i] > kijun[i]:
            sigs.append((i, "UP"))
        elif c[i] < kumo_bot and c[i - 1] >= prev_bot and tenkan[i] < kijun[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s11_donchian_atr_expansion(o, h, l, c, ind):
    """11. Donchian (20) Breakout + Expansión ATR + Tendencia 5m."""
    sigs = []
    hh20, ll20 = ind["hh20"], ind["ll20"]
    atr, atr_ma = ind["atr14"], ind["atr_ma20"]
    t5 = ind["trend5m"]
    for i in range(60, len(c) - 3):
        if np.isnan(hh20[i]) or np.isnan(atr_ma[i]):
            continue
        if atr[i] <= atr_ma[i] * 1.15:
            continue
        if t5[i] == 1 and c[i] > hh20[i] and c[i - 1] <= hh20[i]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < ll20[i] and c[i - 1] >= ll20[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s12_stoch_pullback_trend(o, h, l, c, ind):
    """12. Estocástico (14,3,3) Cruce Extremo + Tendencia 5m y EMA 50."""
    sigs = []
    k, d = ind["stoch_k"], ind["stoch_d"]
    e50 = ind["ema50"]
    t5 = ind["trend5m"]
    for i in range(60, len(c) - 3):
        if np.isnan(d[i - 1]) or np.isnan(e50[i]):
            continue
        if t5[i] == 1 and c[i] > e50[i] and k[i - 1] < 20 and k[i] > d[i] and k[i - 1] <= d[i - 1]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < e50[i] and k[i - 1] > 80 and k[i] < d[i] and k[i - 1] >= d[i - 1]:
            sigs.append((i, "DOWN"))
    return sigs


def s13_pinbar_sr_rsi(o, h, l, c, ind):
    """13. Pin Bar / Martillo en S/R (30 velas) + RSI Extremo."""
    sigs = []
    hh30, ll30 = ind["hh30"], ind["ll30"]
    rsi = ind["rsi14"]
    atr = ind["atr14"]
    for i in range(60, len(c) - 3):
        if np.isnan(hh30[i]) or np.isnan(rsi[i]) or np.isnan(atr[i]) or atr[i] <= 0:
            continue
        rng = h[i] - l[i]
        if rng < atr[i] * 0.9:
            continue
        upper_wick = h[i] - max(o[i], c[i])
        lower_wick = min(o[i], c[i]) - l[i]
        if h[i] >= hh30[i] and upper_wick / rng >= 0.65 and rsi[i] > 68:
            sigs.append((i, "DOWN"))
        elif l[i] <= ll30[i] and lower_wick / rng >= 0.65 and rsi[i] < 32:
            sigs.append((i, "UP"))
    return sigs


def s14_marubozu_baseline(o, h, l, c, ind):
    """14. [Referencia Actual] Vela Marubozu (>1.8 ATR) + EMA(20)."""
    sigs = []
    atr = ind["atr14"]
    e20 = ind["ema20"]
    for i in range(60, len(c) - 3):
        if np.isnan(atr[i]) or np.isnan(e20[i]) or atr[i] <= 0:
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        body = abs(c[i] - o[i])
        if rng > atr[i] * 1.8 and (body / rng) >= 0.75:
            if c[i] > o[i] and c[i] > e20[i]:
                sigs.append((i, "UP"))
            elif c[i] < o[i] and c[i] < e20[i]:
                sigs.append((i, "DOWN"))
    return sigs


def simulate_signals(
    epochs: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: List[Tuple[int, str]],
    barrier_pct: float,
) -> Tuple[int, int, Dict[int, List[int]]]:
    wins = 0
    losses = 0
    by_hour: Dict[int, List[int]] = defaultdict(lambda: [0, 0])
    last_exit_idx = -1
    for idx, direction in signals:
        if idx <= last_exit_idx or idx + 2 >= len(closes):
            continue
        entry = closes[idx]
        dist = entry * barrier_pct
        if direction == "UP":
            touched = (highs[idx + 1] >= entry + dist) or (highs[idx + 2] >= entry + dist)
        else:
            touched = (lows[idx + 1] <= entry - dist) or (lows[idx + 2] <= entry - dist)

        hr = datetime.fromtimestamp(int(epochs[idx]), tz=CCS_TZ).hour
        if touched:
            wins += 1
            by_hour[hr][0] += 1
        else:
            losses += 1
            by_hour[hr][1] += 1
        last_exit_idx = idx + 2
    return wins, losses, by_hour


def push_tab(tab_name: str, headers: List[str], rows: List[list]) -> None:
    if not APPS_SCRIPT_URL:
        logger.warning("APPS_SCRIPT_URL no configurada; omitiendo envío de pestaña %s", tab_name)
        return
    payload = {
        "secret": APPS_SCRIPT_SECRET,
        "action": "write_tab",
        "tab_name": tab_name,
        "headers": headers,
        "rows": rows,
    }
    resp = requests.post(APPS_SCRIPT_URL, json=payload, timeout=45)
    resp.raise_for_status()
    logger.info("Pestaña '%s' actualizada (%d filas): %s", tab_name, len(rows), resp.text[:150])


async def run_lab_contexto():
    logger.info(
        "Iniciando Laboratorio v2 (Contexto SMC/Liquidez/Indicadores) | Días: %d | Pago objetivo: %.2f:1 (mín 1.55)",
        DAYS_HISTORY, TARGET_PAYOUT,
    )
    req_counter = [0]

    strategies = {
        "1. Barrido de Liquidez (Sweep + Rechazo)": s1_liquidity_sweep,
        "2. Imán de Liquidez (Equal H/L + MACD)": s2_liquidity_magnet,
        "3. Order Block (OB) Mitigación + 5m": s3_order_block_mitigation,
        "4. Fair Value Gap (FVG) + Tendencia 5m": s4_fvg_mitigation,
        "5. Ruptura Estructura (BOS) + 5m + ADX": s5_bos_mtf_adx,
        "6. Squeeze Volatilidad (BB/Keltner) + 5m": s6_volatility_squeeze,
        "7. Multi-Timeframe (5m+1m) + MACD + ADX": s7_mtf_macd_adx,
        "8. SuperTrend + EMA 200 + Pullback": s8_supertrend_ema200,
        "9. Zonas S/R 15m + Divergencia RSI": s9_sr15m_rsi_divergence,
        "10. Ichimoku (Ruptura Nube Kumo)": s10_ichimoku_kumo,
        "11. Donchian (20) + Expansión ATR + 5m": s11_donchian_atr_expansion,
        "12. Estocástico Extremo + Tendencia 5m": s12_stoch_pullback_trend,
        "13. Pin Bar en S/R (30v) + RSI Extremo": s13_pinbar_sr_rsi,
        "14. [Actual] Marubozu + EMA(20)": s14_marubozu_baseline,
    }

    strat_totals = {name: [0, 0, 0.0, 0.0] for name in strategies}  # wins, losses, pnl_$10, sum_ratio_weighted
    strat_market_rows = []
    strat_hours = {name: defaultdict(lambda: [0, 0]) for name in strategies}
    calibration_rows = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym in SYMBOLS:
            cal = await calibrate_live_barrier_pct(ws, sym, TARGET_PAYOUT, req_counter)
            if not cal:
                logger.warning("No se pudo calibrar barrera para %s; saltando", sym)
                continue
            barrier_pct, actual_ratio = cal
            candles = await fetch_historical_candles(ws, sym, DAYS_HISTORY, req_counter)
            logger.info(
                "%s | Velas: %d | Barrera: %.4f%% (pago real %.2fx)",
                sym, len(candles), barrier_pct * 100, actual_ratio,
            )
            calibration_rows.append([
                sym, len(candles), round(barrier_pct * 100, 4), round(actual_ratio, 2)
            ])

            epochs = np.array([int(c["epoch"]) for c in candles], dtype=np.int64)
            opens = np.array([float(c["open"]) for c in candles], dtype=float)
            highs = np.array([float(c["high"]) for c in candles], dtype=float)
            lows = np.array([float(c["low"]) for c in candles], dtype=float)
            closes = np.array([float(c["close"]) for c in candles], dtype=float)

            atr14 = atr_series(highs, lows, closes, 14)
            m_line, m_sig, m_hist = macd_series(closes)
            st_k, st_d = stochastic_series(highs, lows, closes)
            res15, sup15 = build_htf_zones_15m(epochs, highs, lows)

            # Ichimoku components (sin lookahead: nube desplazada 26 velas atrás)
            tenkan = (rolling_max_prev(highs, 9) + rolling_min_prev(lows, 9)) / 2.0
            kijun = (rolling_max_prev(highs, 26) + rolling_min_prev(lows, 26)) / 2.0
            raw_span_a = (tenkan + kijun) / 2.0
            raw_span_b = (rolling_max_prev(highs, 52) + rolling_min_prev(lows, 52)) / 2.0
            span_a = np.full(len(closes), np.nan)
            span_b = np.full(len(closes), np.nan)
            span_a[26:] = raw_span_a[:-26]
            span_b[26:] = raw_span_b[:-26]

            ind = {
                "atr14": atr14,
                "atr_ma20": sma(atr14, 20),
                "rsi14": rsi_series(closes, 14),
                "adx14": adx_series(highs, lows, closes, 14),
                "ema20": ema(closes, 20),
                "ema50": ema(closes, 50),
                "ema200": ema(closes, 200),
                "bb20": bollinger(closes, 20, 2.0),
                "macd_line": m_line,
                "macd_sig": m_sig,
                "macd_hist": m_hist,
                "stoch_k": st_k,
                "stoch_d": st_d,
                "supertrend": supertrend_series(highs, lows, closes, 10, 3.0),
                "hh15": rolling_max_prev(highs, 15),
                "ll15": rolling_min_prev(lows, 15),
                "hh20": rolling_max_prev(highs, 20),
                "ll20": rolling_min_prev(lows, 20),
                "hh25": rolling_max_prev(highs, 25),
                "ll25": rolling_min_prev(lows, 25),
                "hh30": rolling_max_prev(highs, 30),
                "ll30": rolling_min_prev(lows, 30),
                "trend5m": build_htf_trend_5m(epochs, closes),
                "res15": res15,
                "sup15": sup15,
                "tenkan": tenkan,
                "kijun": kijun,
                "span_a": span_a,
                "span_b": span_b,
            }

            for name, fn in strategies.items():
                sigs = fn(opens, highs, lows, closes, ind)
                w, l, by_hr = simulate_signals(epochs, highs, lows, closes, sigs, barrier_pct)
                tot = w + l
                pnl_10 = round(w * (10.0 * actual_ratio) - l * 10.0, 2)
                strat_totals[name][0] += w
                strat_totals[name][1] += l
                strat_totals[name][2] += pnl_10
                strat_totals[name][3] += actual_ratio * tot

                for hr, (hw, hl) in by_hr.items():
                    strat_hours[name][hr][0] += hw
                    strat_hours[name][hr][1] += hl

                if tot >= 15:
                    wr = (w / tot) * 100.0
                    ev = (w * actual_ratio - l) / tot
                    strat_market_rows.append([
                        name, sym, tot, round(tot / DAYS_HISTORY, 1), w, l, round(wr, 2), round(ev, 4), pnl_10
                    ])

    ranking_rows = []
    for name, (w, l, pnl_10, sum_ratio) in strat_totals.items():
        tot = w + l
        avg_ratio = (sum_ratio / tot) if tot > 0 else TARGET_PAYOUT
        eq_wr = round((1.0 / (1.0 + avg_ratio)) * 100.0, 2)
        wr = round((w / tot) * 100.0, 2) if tot > 0 else 0.0
        ev = round(pnl_10 / (tot * 10.0), 4) if tot > 0 else 0.0
        per_day = round(tot / DAYS_HISTORY, 1)
        verdict = "RENTABLE" if ev > 0.02 else ("NEUTRAL" if ev >= -0.03 else "NEGATIVA")
        ranking_rows.append([
            name, f"{avg_ratio:.2f}:1", tot, per_day, w, l, wr, eq_wr, ev, round(pnl_10, 2), verdict
        ])
    ranking_rows.sort(key=lambda r: r[8], reverse=True)

    logger.info("=== RANKING CONTEXTO TOUCH (%d días, pago >= 1.55:1) ===", DAYS_HISTORY)
    for r in ranking_rows:
        logger.info("%s | Trades: %d (%.1f/día) | WR: %.2f%% (eq %.2f%%) | EV: %+.4f | P&L($10): %+.2f | %s",
                    r[0], r[2], r[3], r[6], r[7], r[8], r[9], r[10])

    push_tab(
        "Ranking Contexto Touch",
        [
            "Estrategia", "Pago Real Prom", "Total Trades", "Señales/Día", "Ganadas", "Perdidas",
            "% Acierto", "Equilibrio (%)", "Expectativa ($/$1)", "P&L ($10 fijo)", "Veredicto",
        ],
        ranking_rows,
    )

    strat_market_rows.sort(key=lambda r: r[7], reverse=True)
    push_tab(
        "Top Contexto x Mercado",
        ["Estrategia", "Mercado", "Trades", "Señales/Día", "Ganadas", "Perdidas", "% Acierto", "Expectativa ($/$1)", "P&L ($10 fijo)"],
        strat_market_rows[:40],
    )

    push_tab(
        "Calibración Deriv",
        ["Mercado", "Velas Analizadas", "Barrera Real (%)", "Pago Neto Real (x)"],
        calibration_rows,
    )


if __name__ == "__main__":
    asyncio.run(run_lab_contexto())
