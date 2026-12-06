import asyncio
import json
import logging
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import websockets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_lab_vanillas")

DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
SYMBOLS = [
    "R_10", "R_25", "R_50", "R_75", "R_100",
    "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V",
]

DAYS_HISTORY = int(os.getenv("DAYS_HISTORY", "30"))
APPS_SCRIPT_URL = os.getenv("APPS_SCRIPT_URL", "")
APPS_SCRIPT_SECRET = os.getenv("APPS_SCRIPT_SECRET", "")

DURATIONS_MIN = [5, 15, 30, 60]
STRIKE_PROFILES = [
    ("ATM", 0.0),          # Strike en el precio actual
    ("OTM_Mod", 0.50),     # ~0.5x movimiento esperado
    ("OTM_Agres", 1.00),   # ~1.0x movimiento esperado
]
EXIT_MODES = [
    "Hold (Vencimiento)",
    "TP +100% (2x)",
    "TP +200% (3x)",
    "Trailing (+100% / -30%)",
]


# ============================================================
# INDICADORES VECTORIZADOS RÁPIDOS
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


def macd_series(closes: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9):
    e_fast = ema(closes, fast)
    e_slow = ema(closes, slow)
    line = e_fast - e_slow
    sig = np.full(len(closes), np.nan)
    valid_idx = np.where(~np.isnan(line))[0]
    if len(valid_idx) >= signal:
        start = valid_idx[0]
        sig[start:] = ema(line[start:], signal)
    return line, sig, line - sig


def supertrend_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 10, mult: float = 3.0) -> np.ndarray:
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
    n = len(arr)
    out = np.full(n, np.nan)
    if n <= window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(arr[:-1], window)
    out[window:] = np.max(win, axis=1)
    return out


def rolling_min_prev(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    if n <= window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(arr[:-1], window)
    out[window:] = np.min(win, axis=1)
    return out


def build_htf_trend_5m(epochs: np.ndarray, closes: np.ndarray) -> np.ndarray:
    n = len(closes)
    trend_1m = np.zeros(n, dtype=np.int8)
    buckets = epochs // 300
    c5, b_ends = [], []
    for i in range(n):
        if i == n - 1 or buckets[i + 1] != buckets[i]:
            c5.append(closes[i])
            b_ends.append(i)
    c5_arr = np.array(c5, dtype=float)
    e20 = ema(c5_arr, 20)
    e50 = ema(c5_arr, 50)
    cur_trend, end_ptr = 0, 0
    for i in range(n):
        while end_ptr < len(b_ends) and b_ends[end_ptr] < i:
            if not np.isnan(e50[end_ptr]):
                cur_trend = 1 if e20[end_ptr] > e50[end_ptr] else -1
            end_ptr += 1
        trend_1m[i] = cur_trend
    return trend_1m


# ============================================================
# CLIENTE DERIV: CALIBRACIÓN REAL DE VANILLAS + HISTÓRICO 30 DÍAS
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


async def calibrate_vanilla_quotes(
    ws, symbol: str, req_counter: List[int]
) -> Dict[Tuple[int, str], Tuple[float, float, float]]:
    """
    Calibra VANILLALONGCALL real en vivo para cada (duration_min, strike_label).
    Devuelve dict[(dur_min, strike_label)] = (strike_offset_pct, mult_per_frac, payout_per_point).
    """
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
        return {}
    spot = float(candles[-1]["close"])
    ranges = [float(c["high"]) - float(c["low"]) for c in candles[-14:]]
    atr_1m = max(sum(ranges) / len(ranges), spot * 0.0001)

    req_counter[0] += 1
    tick_resp = await ws_request(
        ws,
        {"ticks_history": symbol, "count": 1, "end": "latest", "style": "ticks"},
        req_counter[0],
    )
    pip_size = int(tick_resp.get("pip_size", 2))

    # Consultar contracts_for SIN product_type para obtener todos los contratos Vanilla y sus strikes exactos
    req_counter[0] += 1
    cf_resp = await ws_request(
        ws,
        {"contracts_for": symbol, "currency": "USD"},
        req_counter[0],
    )
    available_barriers = []
    vanilla_items = [
        item for item in cf_resp.get("contracts_for", {}).get("available", [])
        if "VANILLA" in str(item.get("contract_type", "")).upper()
    ]
    if symbol == SYMBOLS[0]:
        if vanilla_items:
            logger.info("Debug contracts_for Vanilla (%s): %s", symbol, json.dumps(vanilla_items[0])[:350])
        else:
            ctypes = sorted({str(it.get("contract_type")) for it in cf_resp.get("contracts_for", {}).get("available", [])})
            logger.warning("Debug contracts_for (%s) sin VANILLA. Tipos disponibles: %s | err=%s", symbol, ctypes, cf_resp.get("error"))

    for item in vanilla_items:
        if item.get("contract_type") == "VANILLALONGCALL":
            for key in ("available_barriers", "barrier_choices"):
                if item.get(key):
                    available_barriers = [str(b) for b in item[key]]
                    break
            if available_barriers:
                break

    quotes: Dict[Tuple[int, str], Tuple[float, float, float]] = {}
    consec_err = 0
    logged_err = False
    logged_ok = False

    for dur in DURATIONS_MIN:
        exp_move = atr_1m * math.sqrt(dur)
        for label, mult_move in STRIKE_PROFILES:
            target_off = round(exp_move * mult_move, pip_size)
            barrier_candidates = []
            if available_barriers:
                # Filtrar solo offsets positivos/cero para CALL y elegir el más cercano al objetivo
                pos_barriers = []
                for b in available_barriers:
                    try:
                        val = float(b)
                        if val >= 0:
                            pos_barriers.append((val, b))
                    except Exception:
                        pass
                if pos_barriers:
                    pos_barriers.sort(key=lambda x: abs(x[0] - target_off))
                    barrier_candidates.append(pos_barriers[0][1])

            if label == "ATM":
                for cand in (f"+{0.0:.{pip_size}f}", "+0.00", "+0.0"):
                    if cand not in barrier_candidates:
                        barrier_candidates.append(cand)
            else:
                cand = f"+{target_off:.{pip_size}f}"
                if cand not in barrier_candidates:
                    barrier_candidates.append(cand)

            for b_str in barrier_candidates:
                req_counter[0] += 1
                resp = await ws_request(
                    ws,
                    {
                        "proposal": 1,
                        "amount": 10.0,
                        "basis": "stake",
                        "contract_type": "VANILLALONGCALL",
                        "currency": "USD",
                        "duration": dur,
                        "duration_unit": "m",
                        "underlying_symbol": symbol,
                        "barrier": b_str,
                    },
                    req_counter[0],
                )
                if "error" in resp:
                    if not logged_err and symbol == SYMBOLS[0]:
                        logger.warning("Debug error proposal Vanilla (%s %dm %s): %s", symbol, dur, b_str, resp["error"])
                        logged_err = True
                    consec_err += 1
                    if consec_err >= 3:
                        req_counter[0] += 1
                        await ws_request(ws, {"ping": 1}, req_counter[0])
                        consec_err = 0
                    continue

                consec_err = 0
                prop = resp.get("proposal", {})
                if not logged_ok and symbol == SYMBOLS[0]:
                    logger.info("Debug OK proposal Vanilla (%s %dm %s): %s", symbol, dur, b_str, json.dumps(prop)[:350])
                    logged_ok = True
                ask = float(prop.get("ask_price", 10.0))
                p_spot = float(prop.get("spot", spot))
                # Extraer payout_per_point (puede venir en proposal o en contract_details)
                ppp = prop.get("number_of_contracts")
                if ppp is None:
                    ppp = prop.get("payout_per_point")
                if ppp is None:
                    details = prop.get("contract_details", {})
                    ppp = details.get("payout_per_point") or details.get("number_of_contracts")
                if ppp is None or float(ppp) <= 0 or ask <= 0 or p_spot <= 0:
                    continue

                ppp_val = float(ppp)
                # Determinar strike exacto devuelto por Deriv
                b_val = prop.get("barrier") or prop.get("contract_details", {}).get("barrier")
                if b_val is not None:
                    b_f = float(b_val)
                    if abs(b_f - p_spot) < p_spot * 0.25:
                        strike_off = max(0.0, b_f - p_spot)
                    else:
                        strike_off = max(0.0, b_f)
                else:
                    strike_off = max(0.0, float(b_str))

                strike_pct = strike_off / p_spot
                mult_per_frac = (ppp_val * p_spot) / ask
                quotes[(dur, label)] = (strike_pct, mult_per_frac, ppp_val)
                break

    return quotes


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
# 8 ESTRATEGIAS DE ENTRADA
# ============================================================
def s1_mtf_macd_adx(o, h, l, c, ind):
    sigs = []
    t5, adx = ind["trend5m"], ind["adx14"]
    m_line, m_sig, e20 = ind["macd_line"], ind["macd_sig"], ind["ema20"]
    for i in range(60, len(c) - 65):
        if np.isnan(adx[i]) or np.isnan(m_sig[i - 1]) or np.isnan(e20[i]) or adx[i] < 25:
            continue
        if t5[i] == 1 and c[i] > e20[i] and m_line[i] > m_sig[i] and m_line[i - 1] <= m_sig[i - 1]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < e20[i] and m_line[i] < m_sig[i] and m_line[i - 1] >= m_sig[i - 1]:
            sigs.append((i, "DOWN"))
    return sigs


def s2_squeeze_5m(o, h, l, c, ind):
    sigs = []
    bb_u, bb_m, bb_l = ind["bb20"]
    atr, t5 = ind["atr14"], ind["trend5m"]
    for i in range(60, len(c) - 65):
        if np.isnan(bb_u[i - 1]) or np.isnan(atr[i - 1]) or atr[i] <= 0:
            continue
        was_sq = (bb_u[i - 1] < bb_m[i - 1] + 1.5 * atr[i - 1]) and (bb_l[i - 1] > bb_m[i - 1] - 1.5 * atr[i - 1])
        if not was_sq:
            continue
        body = abs(c[i] - o[i])
        if t5[i] == 1 and c[i] > bb_u[i] and body >= 1.0 * atr[i]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < bb_l[i] and body >= 1.0 * atr[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s3_donchian_atr_5m(o, h, l, c, ind):
    sigs = []
    hh20, ll20 = ind["hh20"], ind["ll20"]
    atr, atr_ma, t5 = ind["atr14"], ind["atr_ma20"], ind["trend5m"]
    for i in range(60, len(c) - 65):
        if np.isnan(hh20[i]) or np.isnan(atr_ma[i]) or atr[i] <= atr_ma[i] * 1.15:
            continue
        if t5[i] == 1 and c[i] > hh20[i] and c[i - 1] <= hh20[i]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < ll20[i] and c[i - 1] >= ll20[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s4_bos_5m_adx(o, h, l, c, ind):
    sigs = []
    t5, adx = ind["trend5m"], ind["adx14"]
    hh15, ll15, atr = ind["hh15"], ind["ll15"], ind["atr14"]
    for i in range(60, len(c) - 65):
        if np.isnan(adx[i]) or np.isnan(hh15[i]) or np.isnan(atr[i]) or adx[i] < 25:
            continue
        body = abs(c[i] - o[i])
        if t5[i] == 1 and c[i] > hh15[i] and c[i - 1] <= hh15[i] and body >= 0.8 * atr[i]:
            sigs.append((i, "UP"))
        elif t5[i] == -1 and c[i] < ll15[i] and c[i - 1] >= ll15[i] and body >= 0.8 * atr[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s5_supertrend_ema200(o, h, l, c, ind):
    sigs = []
    st, e200, e20 = ind["supertrend"], ind["ema200"], ind["ema20"]
    for i in range(205, len(c) - 65):
        if np.isnan(e200[i]) or np.isnan(e20[i]):
            continue
        if st[i] == 1 and c[i] > e200[i] and l[i] <= e20[i] and c[i] > e20[i] and c[i] > o[i]:
            sigs.append((i, "UP"))
        elif st[i] == -1 and c[i] < e200[i] and h[i] >= e20[i] and c[i] < e20[i] and c[i] < o[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s6_ichimoku_kumo(o, h, l, c, ind):
    sigs = []
    tenkan, kijun = ind["tenkan"], ind["kijun"]
    span_a, span_b = ind["span_a"], ind["span_b"]
    for i in range(80, len(c) - 65):
        if np.isnan(span_b[i]) or np.isnan(kijun[i]):
            continue
        k_top = max(span_a[i], span_b[i])
        k_bot = min(span_a[i], span_b[i])
        p_top = max(span_a[i - 1], span_b[i - 1])
        p_bot = min(span_a[i - 1], span_b[i - 1])
        if c[i] > k_top and c[i - 1] <= p_top and tenkan[i] > kijun[i]:
            sigs.append((i, "UP"))
        elif c[i] < k_bot and c[i - 1] >= p_bot and tenkan[i] < kijun[i]:
            sigs.append((i, "DOWN"))
    return sigs


def s7_marubozu_ema20(o, h, l, c, ind):
    sigs = []
    atr, e20 = ind["atr14"], ind["ema20"]
    for i in range(60, len(c) - 65):
        if np.isnan(atr[i]) or np.isnan(e20[i]) or atr[i] <= 0:
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        if rng > atr[i] * 1.8 and abs(c[i] - o[i]) / rng >= 0.75:
            if c[i] > o[i] and c[i] > e20[i]:
                sigs.append((i, "UP"))
            elif c[i] < o[i] and c[i] < e20[i]:
                sigs.append((i, "DOWN"))
    return sigs


def s8_bb25_rsi14(o, h, l, c, ind):
    sigs = []
    bb_u, _, bb_l = ind["bb25"]
    rsi = ind["rsi14"]
    for i in range(60, len(c) - 65):
        if np.isnan(bb_u[i]) or np.isnan(rsi[i]):
            continue
        if c[i] <= bb_l[i] and rsi[i] <= 25:
            sigs.append((i, "UP"))
        elif c[i] >= bb_u[i] and rsi[i] >= 75:
            sigs.append((i, "DOWN"))
    return sigs


# ============================================================
# SIMULADOR DE VANILLAS (HOLD, TAKE PROFIT Y TRAILING STOP)
# ============================================================
def simulate_vanilla_trade(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    idx: int,
    direction: str,
    dur_min: int,
    strike_pct: float,
    mult_per_frac: float,
    exit_mode: str,
) -> float:
    """Devuelve el P&L neto por cada $1 arriesgado (ej. -1.0 = pérdida total, +2.5 = +250% neto)."""
    entry = closes[idx]
    end_idx = idx + dur_min
    if direction == "UP":
        strike = entry * (1.0 + strike_pct)
        final_gross = max(0.0, (closes[end_idx] - strike) / entry) * mult_per_frac
    else:
        strike = entry * (1.0 - strike_pct)
        final_gross = max(0.0, (strike - closes[end_idx]) / entry) * mult_per_frac

    if exit_mode == "Hold (Vencimiento)":
        return final_gross - 1.0

    # Para salidas anticipadas usamos valor intrínseco conservador menos 2% spread de venta
    early_sell_factor = 0.98
    if exit_mode == "TP +100% (2x)":
        target_gross = 2.0 / early_sell_factor
        for j in range(idx + 1, end_idx + 1):
            p = highs[j] if direction == "UP" else lows[j]
            g = (max(0.0, (p - strike) / entry) if direction == "UP" else max(0.0, (strike - p) / entry)) * mult_per_frac
            if g >= target_gross:
                return 1.0  # +100% neto
        return final_gross - 1.0

    if exit_mode == "TP +200% (3x)":
        target_gross = 3.0 / early_sell_factor
        for j in range(idx + 1, end_idx + 1):
            p = highs[j] if direction == "UP" else lows[j]
            g = (max(0.0, (p - strike) / entry) if direction == "UP" else max(0.0, (strike - p) / entry)) * mult_per_frac
            if g >= target_gross:
                return 2.0  # +200% neto
        return final_gross - 1.0

    # Trailing Stop dentro del trade: si supera +100% (2.0x bruto) y cae 30% desde el pico -> vende
    peak_gross = 0.0
    trailing_on = False
    for j in range(idx + 1, end_idx + 1):
        p_best = highs[j] if direction == "UP" else lows[j]
        p_close = closes[j]
        g_best = (max(0.0, (p_best - strike) / entry) if direction == "UP" else max(0.0, (strike - p_best) / entry)) * mult_per_frac
        if g_best > peak_gross:
            peak_gross = g_best
        if peak_gross >= 2.0 / early_sell_factor:
            trailing_on = True
        if trailing_on:
            g_close = (max(0.0, (p_close - strike) / entry) if direction == "UP" else max(0.0, (strike - p_close) / entry)) * mult_per_frac
            if g_close <= peak_gross * 0.70:
                return (g_close * early_sell_factor) - 1.0
    return final_gross - 1.0


def push_tab(tab_name: str, headers: List[str], rows: List[list]) -> None:
    if not APPS_SCRIPT_URL:
        logger.warning("APPS_SCRIPT_URL no configurada; omitiendo pestaña %s", tab_name)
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


async def run_lab_vanillas():
    logger.info("Iniciando Laboratorio de Opciones Vanilla | Días: %d | 10 mercados", DAYS_HISTORY)
    req_counter = [0]

    strategies = {
        "1. MTF (5m+1m) + MACD + ADX": s1_mtf_macd_adx,
        "2. Squeeze (BB/Keltner) + 5m": s2_squeeze_5m,
        "3. Donchian (20) + ATR + 5m": s3_donchian_atr_5m,
        "4. Ruptura BOS + 5m + ADX": s4_bos_5m_adx,
        "5. SuperTrend + EMA 200": s5_supertrend_ema200,
        "6. Ichimoku (Nube Kumo)": s6_ichimoku_kumo,
        "7. Marubozu + EMA(20)": s7_marubozu_ema20,
        "8. Rebote BB(20,2.5) + RSI(14)": s8_bb25_rsi14,
    }

    # Acumuladores: key = (strat, dur, strike_label, exit_mode) -> [trades, wins, sum_pnl, sum_win_pnl, max_pnl]
    combo_stats = defaultdict(lambda: [0, 0, 0.0, 0.0, -1.0])
    # Resumen global por (dur, strike_label, exit_mode)
    profile_stats = defaultdict(lambda: [0, 0, 0.0, 0.0, -1.0])
    calibration_rows = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym in SYMBOLS:
            quotes = await calibrate_vanilla_quotes(ws, sym, req_counter)
            if not quotes:
                logger.warning("Sin cotizaciones Vanilla válidas para %s; saltando", sym)
                continue

            candles = await fetch_historical_candles(ws, sym, DAYS_HISTORY, req_counter)
            logger.info("%s | Velas: %d | Cotizaciones Vanilla calibradas: %d", sym, len(candles), len(quotes))

            for (dur, label), (s_pct, m_frac, ppp) in sorted(quotes.items()):
                calibration_rows.append([
                    sym, f"{dur}m", label, len(candles), round(s_pct * 100, 4), round(ppp, 4), round(m_frac, 2)
                ])

            epochs = np.array([int(c["epoch"]) for c in candles], dtype=np.int64)
            opens = np.array([float(c["open"]) for c in candles], dtype=float)
            highs = np.array([float(c["high"]) for c in candles], dtype=float)
            lows = np.array([float(c["low"]) for c in candles], dtype=float)
            closes = np.array([float(c["close"]) for c in candles], dtype=float)

            atr14 = atr_series(highs, lows, closes, 14)
            m_line, m_sig, _ = macd_series(closes)
            tenkan = (rolling_max_prev(highs, 9) + rolling_min_prev(lows, 9)) / 2.0
            kijun = (rolling_max_prev(highs, 26) + rolling_min_prev(lows, 26)) / 2.0
            raw_sa = (tenkan + kijun) / 2.0
            raw_sb = (rolling_max_prev(highs, 52) + rolling_min_prev(lows, 52)) / 2.0
            span_a = np.full(len(closes), np.nan)
            span_b = np.full(len(closes), np.nan)
            span_a[26:] = raw_sa[:-26]
            span_b[26:] = raw_sb[:-26]

            ind = {
                "atr14": atr14,
                "atr_ma20": sma(atr14, 20),
                "rsi14": rsi_series(closes, 14),
                "adx14": adx_series(highs, lows, closes, 14),
                "ema20": ema(closes, 20),
                "ema200": ema(closes, 200),
                "bb20": bollinger(closes, 20, 2.0),
                "bb25": bollinger(closes, 20, 2.5),
                "macd_line": m_line,
                "macd_sig": m_sig,
                "supertrend": supertrend_series(highs, lows, closes, 10, 3.0),
                "hh15": rolling_max_prev(highs, 15),
                "ll15": rolling_min_prev(lows, 15),
                "hh20": rolling_max_prev(highs, 20),
                "ll20": rolling_min_prev(lows, 20),
                "trend5m": build_htf_trend_5m(epochs, closes),
                "tenkan": tenkan,
                "kijun": kijun,
                "span_a": span_a,
                "span_b": span_b,
            }

            for s_name, s_fn in strategies.items():
                sigs = s_fn(opens, highs, lows, closes, ind)
                if not sigs:
                    continue
                for (dur, label), (s_pct, m_frac, _) in quotes.items():
                    # Evitar solapamiento por duración
                    filtered_sigs = []
                    last_end = -1
                    for idx, direction in sigs:
                        if idx > last_end and idx + dur < len(closes):
                            filtered_sigs.append((idx, direction))
                            last_end = idx + dur

                    for exit_mode in EXIT_MODES:
                        c_key = (s_name, dur, label, exit_mode)
                        p_key = (dur, label, exit_mode)
                        cs = combo_stats[c_key]
                        ps = profile_stats[p_key]
                        for idx, direction in filtered_sigs:
                            pnl = simulate_vanilla_trade(
                                highs, lows, closes, idx, direction, dur, s_pct, m_frac, exit_mode
                            )
                            cs[0] += 1
                            ps[0] += 1
                            if pnl > 0:
                                cs[1] += 1
                                ps[1] += 1
                                cs[3] += pnl
                                ps[3] += pnl
                            cs[2] += pnl
                            ps[2] += pnl
                            if pnl > cs[4]:
                                cs[4] = pnl
                            if pnl > ps[4]:
                                ps[4] = pnl

    # 1. Resumen por Duración x Strike x Salida
    resumen_rows = []
    for (dur, label, exit_mode), (tot, wins, sum_pnl, sum_wpnl, max_pnl) in profile_stats.items():
        if tot == 0:
            continue
        wr = round((wins / tot) * 100.0, 2)
        avg_win = round(sum_wpnl / wins, 2) if wins > 0 else 0.0
        ev = round(sum_pnl / tot, 4)
        spread_est = round(-ev * 100.0, 2)
        verdict = "RENTABLE" if ev > 0.02 else ("CERCA_BE" if ev >= -0.03 else "NEGATIVA")
        resumen_rows.append([
            f"{dur}m", label, exit_mode, tot, wr, f"{avg_win:.2f}x", f"{max_pnl:.2f}x", ev, spread_est, verdict
        ])
    resumen_rows.sort(key=lambda r: r[7], reverse=True)

    push_tab(
        "Resumen Vanillas",
        [
            "Duración", "Strike", "Gestión Salida", "Trades Totales", "% Ganadoras (>0)",
            "Pago Prom. Ganada", "Pago Máx.", "Expectativa ($/$1)", "Spread Est. (%)", "Veredicto",
        ],
        resumen_rows,
    )

    # 2. Top 60 Combinaciones Estrategia x Duración x Strike x Salida
    ranking_rows = []
    for (s_name, dur, label, exit_mode), (tot, wins, sum_pnl, sum_wpnl, max_pnl) in combo_stats.items():
        if tot < 30:
            continue
        wr = round((wins / tot) * 100.0, 2)
        avg_win = round(sum_wpnl / wins, 2) if wins > 0 else 0.0
        ev = round(sum_pnl / tot, 4)
        pnl_10 = round(sum_pnl * 10.0, 2)
        per_day = round(tot / DAYS_HISTORY, 1)
        verdict = "RENTABLE" if ev > 0.02 else ("CERCA_BE" if ev >= -0.03 else "NEGATIVA")
        ranking_rows.append([
            s_name, f"{dur}m", label, exit_mode, tot, per_day, wr, f"{avg_win:.2f}x", f"{max_pnl:.2f}x", ev, pnl_10, verdict
        ])
    ranking_rows.sort(key=lambda r: r[9], reverse=True)

    logger.info("=== TOP 10 VANILLAS (%d días) ===", DAYS_HISTORY)
    for r in ranking_rows[:10]:
        logger.info("%s | %s %s | %s | Trades: %d (%.1f/d) | WR: %.1f%% | PromG: %s | Max: %s | EV: %+.4f | P&L($10): %+.2f",
                    r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10])

    push_tab(
        "Ranking Vanillas",
        [
            "Estrategia", "Duración", "Strike", "Gestión Salida", "Trades", "Señales/Día",
            "% Ganadoras", "Pago Prom. Ganada", "Pago Máx.", "Expectativa ($/$1)", "P&L ($10 fijo)", "Veredicto",
        ],
        ranking_rows[:60],
    )

    # 3. Calibración Vanillas
    push_tab(
        "Calibración Vanillas",
        ["Mercado", "Duración", "Strike", "Velas", "Distancia Strike (%)", "Payout/Point ($10)", "Multiplicador"],
        calibration_rows,
    )


if __name__ == "__main__":
    asyncio.run(run_lab_vanillas())
