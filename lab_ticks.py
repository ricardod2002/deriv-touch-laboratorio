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
logger = logging.getLogger("deriv_lab_ticks")

DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
SYMBOLS = [
    "R_10", "R_25", "R_50", "R_75", "R_100",
    "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V",
]

TICKS_PER_MARKET = int(os.getenv("TICKS_PER_MARKET", "50000"))
TARGET_PAYOUT = float(os.getenv("TARGET_PAYOUT", "2.00"))
APPS_SCRIPT_URL = os.getenv("APPS_SCRIPT_URL", "")
APPS_SCRIPT_SECRET = os.getenv("APPS_SCRIPT_SECRET", "")

TICK_DURATIONS = [5, 7, 10]  # Duraciones objetivo en ticks


# ============================================================
# INDICADORES VECTORIZADOS SOBRE SERIE DE TICKS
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
    clean = np.nan_to_num(arr, nan=0.0)
    csum = np.cumsum(np.insert(clean, 0, 0.0))
    out[period - 1:] = (csum[period:] - csum[:-period]) / period
    return out


def bollinger(arr: np.ndarray, period: int = 20, mult: float = 2.0):
    mid = sma(arr, period)
    n = len(arr)
    std = np.full(n, np.nan)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    csum2 = np.cumsum(np.insert(arr * arr, 0, 0.0))
    mean_v = (csum[period:] - csum[:-period]) / period
    var_v = np.maximum(0.0, (csum2[period:] - csum2[:-period]) / period - mean_v * mean_v)
    std[period - 1:] = np.sqrt(var_v)
    up = mid + mult * std
    dn = mid - mult * std
    bw = np.where(mid > 0, (up - dn) / mid, np.nan)
    return mid, up, dn, bw


def rsi_series(arr: np.ndarray, period: int = 7) -> np.ndarray:
    out = np.full(len(arr), np.nan)
    if len(arr) <= period:
        return out
    diffs = np.diff(arr)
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


def macd_fast(arr: np.ndarray, fast: int = 6, slow: int = 13, sig: int = 5):
    e_fast = ema(arr, fast)
    e_slow = ema(arr, slow)
    line = e_fast - e_slow
    valid_idx = np.where(~np.isnan(line))[0]
    sig_arr = np.full(len(arr), np.nan)
    if len(valid_idx) >= sig:
        start = valid_idx[0]
        sig_arr[start:] = ema(line[start:], sig)
    hist = line - sig_arr
    return line, sig_arr, hist


def rolling_max_prev(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    # Vectorizado por bloques para velocidad sobre 50k ticks
    from numpy.lib.stride_tricks import sliding_window_view
    if n > window:
        win = sliding_window_view(arr[:-1], window)
        out[window:] = np.max(win, axis=1)
    return out


def rolling_min_prev(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    if n > window:
        win = sliding_window_view(arr[:-1], window)
        out[window:] = np.min(win, axis=1)
    return out


def stoch_ticks(arr: np.ndarray, period: int = 9, smooth_d: int = 3):
    hh = rolling_max_prev(arr, period)
    ll = rolling_min_prev(arr, period)
    denom = hh - ll
    k = np.where(denom > 0, 100.0 * (arr - ll) / denom, np.nan)
    d = sma(k, smooth_d)
    return k, d


# ============================================================
# DETECTOR DE ZONAS DE LIQUIDEZ AL TICK (>=2 TOQUES EN 150 TICKS)
# ============================================================
def detect_tick_liquidity_signals(
    p: np.ndarray, avg_step: np.ndarray, lookback: int = 150, pivot: int = 4
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """
    Detecta pivotes locales en ticks sin lookahead (pivote k confirmado en k + pivot).
    Retorna:
      - rebote_sigs: (idx, 'DOWN'/'UP') al tocar el extremo de zona >=2 toques (reversión)
      - ruptura_sigs: (idx, 'UP'/'DOWN') al romper el extremo de zona >=2 toques (continuación)
    """
    n = len(p)
    rebote_sigs: List[Tuple[int, str]] = []
    ruptura_sigs: List[Tuple[int, str]] = []
    res_zones: List[dict] = []
    sup_zones: List[dict] = []

    for i in range(max(40, pivot * 2 + 2), n - 65):
        st = avg_step[i]
        if np.isnan(st) or st <= 0:
            continue

        k = i - pivot - 1
        win = p[k - pivot:k + pivot + 1]
        if p[k] == np.max(win) and p[k] > p[k - 1] and p[k] > p[k + 1]:
            tol = st * 1.5
            matched = False
            for z in res_zones:
                if abs(p[k] - z["level"]) <= tol:
                    z["touches"] += 1
                    z["extreme"] = max(z["extreme"], p[k])
                    z["level"] = (z["level"] + p[k]) / 2.0
                    z["last_idx"] = k
                    matched = True
                    break
            if not matched:
                res_zones.append({"level": p[k], "extreme": p[k], "touches": 1, "last_idx": k, "used": -1})

        if p[k] == np.min(win) and p[k] < p[k - 1] and p[k] < p[k + 1]:
            tol = st * 1.5
            matched = False
            for z in sup_zones:
                if abs(p[k] - z["level"]) <= tol:
                    z["touches"] += 1
                    z["extreme"] = min(z["extreme"], p[k])
                    z["level"] = (z["level"] + p[k]) / 2.0
                    z["last_idx"] = k
                    matched = True
                    break
            if not matched:
                sup_zones.append({"level": p[k], "extreme": p[k], "touches": 1, "last_idx": k, "used": -1})

        # Limpiar zonas vencidas o muy rotas
        res_zones = [z for z in res_zones if (i - z["last_idx"]) <= lookback and p[i - 1] <= z["extreme"] + st * 3.0]
        sup_zones = [z for z in sup_zones if (i - z["last_idx"]) <= lookback and p[i - 1] >= z["extreme"] - st * 3.0]

        for z in res_zones:
            if z["touches"] >= 2 and i > z["used"]:
                if p[i - 1] < z["extreme"] and p[i] >= z["extreme"]:
                    rebote_sigs.append((i, "DOWN"))
                    ruptura_sigs.append((i, "UP"))
                    z["used"] = i + 12
                    break

        for z in sup_zones:
            if z["touches"] >= 2 and i > z["used"]:
                if p[i - 1] > z["extreme"] and p[i] <= z["extreme"]:
                    rebote_sigs.append((i, "UP"))
                    ruptura_sigs.append((i, "DOWN"))
                    z["used"] = i + 12
                    break

    return rebote_sigs, ruptura_sigs


# ============================================================
# 12 ESTRATEGIAS AL TICK
# ============================================================
def build_all_tick_signals(p: np.ndarray) -> Dict[str, List[Tuple[int, str]]]:
    n = len(p)
    diffs = np.zeros(n)
    diffs[1:] = np.diff(p)
    abs_diffs = np.abs(diffs)
    avg_step = sma(abs_diffs, 30)

    e9 = ema(p, 9)
    e20 = ema(p, 20)
    e21 = ema(p, 21)
    e50 = ema(p, 50)
    bb_mid, bb_up, bb_dn, bb_bw = bollinger(p, 20, 2.0)
    bb_bw_ma = sma(bb_bw, 50)
    rsi7 = rsi_series(p, 7)
    _, _, m_hist = macd_fast(p, 6, 13, 5)
    st_k, st_d = stoch_ticks(p, 9, 3)
    hh30 = rolling_max_prev(p, 30)
    ll30 = rolling_min_prev(p, 30)

    s1, s2, s3, s4, s5, s6, s7, s10, s11, s12 = ([] for _ in range(10))

    # Precalcular rachas consecutivas
    up_streak = np.zeros(n, dtype=int)
    dn_streak = np.zeros(n, dtype=int)
    for i in range(1, n):
        if diffs[i] > 0:
            up_streak[i] = up_streak[i - 1] + 1
        elif diffs[i] < 0:
            dn_streak[i] = dn_streak[i - 1] + 1

    # Desplazamiento en 3 ticks
    move3 = np.zeros(n)
    move3[3:] = p[3:] - p[:-3]

    start = 80
    end = n - 65

    for i in range(start, end):
        st = avg_step[i]
        if np.isnan(st) or st <= 0 or np.isnan(e50[i]) or np.isnan(bb_bw_ma[i]) or np.isnan(m_hist[i - 1]):
            continue

        # 1. Combo Clásico (EMA20/50 + BB + RSI7 + MACD)
        if p[i] > e20[i] > e50[i] and p[i] >= bb_up[i] and rsi7[i] > 60 and m_hist[i] > m_hist[i - 1] and m_hist[i] > 0:
            s1.append((i, "UP"))
        elif p[i] < e20[i] < e50[i] and p[i] <= bb_dn[i] and rsi7[i] < 40 and m_hist[i] < m_hist[i - 1] and m_hist[i] < 0:
            s1.append((i, "DOWN"))

        # 2. BB Squeeze + Ruptura Explosiva (20t)
        if bb_bw[i - 1] < bb_bw_ma[i - 1] * 0.78:
            if p[i] > bb_up[i] and p[i - 1] <= bb_up[i - 1]:
                s2.append((i, "UP"))
            elif p[i] < bb_dn[i] and p[i - 1] >= bb_dn[i - 1]:
                s2.append((i, "DOWN"))

        # 3. Breakout Rango Corto / Fractal (30t)
        if p[i] > hh30[i] and p[i - 1] <= hh30[i - 1] and abs_diffs[i] > st * 1.1:
            s3.append((i, "UP"))
        elif p[i] < ll30[i] and p[i - 1] >= ll30[i - 1] and abs_diffs[i] > st * 1.1:
            s3.append((i, "DOWN"))

        # 4. Racha de Momentum (4 ticks seguidos -> Continuación)
        if up_streak[i] == 4:
            s4.append((i, "UP"))
        elif dn_streak[i] == 4:
            s4.append((i, "DOWN"))

        # 5. Spike Aceleración (3t > 2.5x prom -> Continuación)
        if move3[i] > st * 3.8 and diffs[i] > 0:
            s5.append((i, "UP"))
        elif move3[i] < -st * 3.8 and diffs[i] < 0:
            s5.append((i, "DOWN"))

        # 6. Cruce EMA Rápida (9/21t) + Pendiente
        if e9[i] > e21[i] and e9[i - 1] <= e21[i - 1] and diffs[i] > 0:
            s6.append((i, "UP"))
        elif e9[i] < e21[i] and e9[i - 1] >= e21[i - 1] and diffs[i] < 0:
            s6.append((i, "DOWN"))

        # 7. Estocástico Rápido (9,3) + Micro-Tendencia EMA 50
        if not np.isnan(st_d[i - 1]):
            if p[i] > e50[i] and st_k[i - 1] < 20 and st_k[i] > st_d[i] and st_k[i - 1] <= st_d[i - 1]:
                s7.append((i, "UP"))
            elif p[i] < e50[i] and st_k[i - 1] > 80 and st_k[i] < st_d[i] and st_k[i - 1] >= st_d[i - 1]:
                s7.append((i, "DOWN"))

        # 10. Spike Agotamiento + RSI(7) Extremo (>80/<20 -> Rebote)
        if move3[i] > st * 3.5 and rsi7[i] >= 82:
            s10.append((i, "DOWN"))
        elif move3[i] < -st * 3.5 and rsi7[i] <= 18:
            s10.append((i, "UP"))

        # 11. Racha Agotamiento (5 ticks seguidos -> Rebote)
        if up_streak[i] == 5:
            s11.append((i, "DOWN"))
        elif dn_streak[i] == 5:
            s11.append((i, "UP"))

        # 12. Baseline Aleatoria (cada 40 ticks alternando UP/DOWN)
        if i % 40 == 0:
            s12.append((i, "UP" if (i // 40) % 2 == 0 else "DOWN"))

    s8_rebote, s9_ruptura = detect_tick_liquidity_signals(p, avg_step, lookback=150, pivot=4)

    return {
        "1. Combo Clásico (EMA20/50 + BB + RSI7 + MACD)": s1,
        "2. BB Squeeze + Ruptura Explosiva (20t)": s2,
        "3. Breakout Rango Corto / Fractal (30t)": s3,
        "4. Racha Momentum (4 ticks) [Continuación]": s4,
        "5. Spike Aceleración (3t) [Continuación]": s5,
        "6. Cruce EMA Rápida (9/21t) + Pendiente": s6,
        "7. Estocástico Rápido (9,3) + EMA 50": s7,
        "8. Sniper Liquidez al Tick (>=2 toques) [Rebote]": s8_rebote,
        "9. Ruptura Liquidez al Tick (>=2 toques) [Cont.]": s9_ruptura,
        "10. Spike Agotamiento + RSI(7) Extremo [Rebote]": s10,
        "11. Racha Agotamiento (5 ticks) [Rebote]": s11,
        "12. [Baseline] Aleatoria (Medir Spread)": s12,
    }


def simulate_ticks(
    epochs: np.ndarray,
    prices: np.ndarray,
    signals: List[Tuple[int, str]],
    duration_ticks: int,
    barrier_pct: float,
    actual_ratio: float,
) -> Tuple[int, int, List[Tuple[int, bool, float]]]:
    wins, losses = 0, 0
    outcomes: List[Tuple[int, bool, float]] = []
    last_exit = -1
    n = len(prices)
    for idx, direction in signals:
        if idx <= last_exit or idx + duration_ticks >= n:
            continue
        entry = prices[idx]
        dist = entry * barrier_pct
        future = prices[idx + 1: idx + 1 + duration_ticks]
        if direction == "UP":
            won = bool(np.max(future) >= entry + dist)
        else:
            won = bool(np.min(future) <= entry - dist)
        if won:
            wins += 1
        else:
            losses += 1
        outcomes.append((int(epochs[idx]), won, actual_ratio))
        last_exit = idx + duration_ticks
    return wins, losses, outcomes


# ============================================================
# SIMULADOR DE 6 GESTIONES DE RIESGO (Riesgo $50, Meta $50)
# ============================================================
def compute_be_ladder(steps: int, risk_daily: float, ratio: float) -> List[float]:
    """Calcula los stakes exactos de una escalera Break-Even de N pasos para un ratio dado."""
    weights = [1.0]
    cum = 1.0
    for _ in range(1, steps):
        w = cum / ratio
        weights.append(w)
        cum += w
    total_w = sum(weights)
    return [risk_daily * (w / total_w) for w in weights]


def trailing_floor_actual(peak: float, meta: float = 50.0) -> Optional[float]:
    if peak < meta * 0.60:  # < $30
        return None
    if peak < meta * 0.80:  # $30..$39.99 -> $0 BE
        return 0.0
    if peak < meta * 1.00:  # $40..$49.99 -> +$25
        return meta * 0.50
    extra_steps = int((peak - meta) // (meta * 0.50))
    return meta * (0.75 + extra_steps * 0.40)


def trailing_floor_protector(peak: float, meta: float = 50.0) -> Optional[float]:
    if peak < meta * 0.50:  # < $25
        return None
    if peak < meta * 0.80:  # $25..$39.99 -> asegura +$10
        return meta * 0.20
    if peak < meta * 1.00:  # $40..$49.99 -> asegura +$25
        return meta * 0.50
    extra_steps = int((peak - meta) // (meta * 0.50))
    return meta * (0.75 + extra_steps * 0.40)


def simulate_risk_plan(
    outcomes: List[Tuple[int, bool, float]], plan: str, risk: float = 50.0, meta: float = 50.0
) -> dict:
    """Ejecuta sesiones consecutivas completas sobre el flujo cronológico real de trades."""
    if not outcomes:
        return {"sessions": 0, "win_pct": 0.0, "be_pct": 0.0, "loss_pct": 0.0, "pnl": 0.0, "max_dd": 0.0, "best": 0.0}

    avg_r = float(np.mean([o[2] for o in outcomes]))
    ladder4 = compute_be_ladder(4, risk, avg_r)
    ladder5 = compute_be_ladder(5, risk, avg_r)

    session_pnls: List[float] = []
    idx = 0
    n = len(outcomes)

    while idx < n:
        pnl = 0.0
        peak = 0.0
        step = 0
        paroli_streak = 0
        dalembert_stake = 8.0
        closed = False

        while idx < n:
            _, won, r = outcomes[idx]
            idx += 1

            # Determinar stake según plan
            if plan == "fixed":
                stake = 10.0
                if risk + pnl < stake:
                    stake = max(1.0, risk + pnl)
            elif plan in ("ladder4_actual", "ladder4_prot"):
                stake = ladder4[min(step, len(ladder4) - 1)]
                if risk + pnl < stake:
                    stake = max(0.5, risk + pnl)
            elif plan == "ladder5":
                stake = ladder5[min(step, len(ladder5) - 1)]
                if risk + pnl < stake:
                    stake = max(0.5, risk + pnl)
            elif plan == "paroli":
                stake = 10.0 if paroli_streak == 0 else min(20.0, risk + pnl)
                if risk + pnl < stake:
                    stake = max(1.0, risk + pnl)
            elif plan == "dalembert":
                stake = min(dalembert_stake, max(1.0, risk + pnl))
            else:
                stake = 10.0

            # Resultado del trade
            if won:
                pnl += stake * r
                step = 0
                paroli_streak = (paroli_streak + 1) % 2
                dalembert_stake = max(8.0, dalembert_stake - 4.0)
            else:
                pnl -= stake
                step += 1
                paroli_streak = 0
                dalembert_stake = min(24.0, dalembert_stake + 4.0)

            if pnl > peak:
                peak = pnl

            # Condiciones de cierre de sesión
            if pnl <= -risk + 0.01:
                pnl = -risk
                closed = True
                break

            if plan in ("fixed", "dalembert", "paroli"):
                if pnl >= meta:
                    closed = True
                    break
            elif plan in ("ladder4_actual", "ladder5"):
                floor = trailing_floor_actual(peak, meta)
                if floor is not None and pnl <= floor + 0.01:
                    closed = True
                    break
                if (plan == "ladder4_actual" and step >= 4) or (plan == "ladder5" and step >= 5):
                    closed = True
                    break
            elif plan == "ladder4_prot":
                floor = trailing_floor_protector(peak, meta)
                if floor is not None and pnl <= floor + 0.01:
                    closed = True
                    break
                if step >= 4:
                    closed = True
                    break

        if closed:
            session_pnls.append(round(pnl, 2))

    if not session_pnls:
        return {"sessions": 0, "win_pct": 0.0, "be_pct": 0.0, "loss_pct": 0.0, "pnl": 0.0, "max_dd": 0.0, "best": 0.0}

    tot_s = len(session_pnls)
    win_s = sum(1 for x in session_pnls if x > 1.0)
    be_s = sum(1 for x in session_pnls if -1.0 <= x <= 1.0)
    loss_s = sum(1 for x in session_pnls if x < -1.0)

    eq = 0.0
    max_eq = 0.0
    max_dd = 0.0
    for x in session_pnls:
        eq += x
        if eq > max_eq:
            max_eq = eq
        dd = max_eq - eq
        if dd > max_dd:
            max_dd = dd

    return {
        "sessions": tot_s,
        "win_pct": round((win_s / tot_s) * 100.0, 1),
        "be_pct": round((be_s / tot_s) * 100.0, 1),
        "loss_pct": round((loss_s / tot_s) * 100.0, 1),
        "pnl": round(sum(session_pnls), 2),
        "max_dd": round(max_dd, 2),
        "best": round(max(session_pnls), 2),
    }


# ============================================================
# CLIENTE DERIV (VERIFICACIÓN REAL DE TICKS + DESCARGA DE TICKS)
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


async def calibrate_onetouch_duration(
    ws,
    symbol: str,
    duration: int,
    duration_unit: str,
    spot: float,
    pip_size: int,
    tick_std: float,
    target_payout: float,
    req_counter: List[int],
    debug_log: bool = False,
) -> Tuple[Optional[Tuple[float, float]], str]:
    """Calibra ONETOUCH para (duration, duration_unit) buscando target_payout (ej. 2.00x)."""
    scale = math.sqrt(duration if duration_unit == "t" else duration * 45)
    low = max(tick_std * 0.2, 10 ** (-pip_size))
    high = max(tick_std * scale * 6.0, low * 20.0)
    best_offset, best_ratio = None, None
    last_err = ""

    for attempt in range(10):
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
                "duration": duration,
                "duration_unit": duration_unit,
                "underlying_symbol": symbol,
                "barrier": barrier_str,
            },
            req_counter[0],
        )
        if "error" in resp:
            err_msg = str(resp["error"].get("message", ""))
            last_err = err_msg
            low_msg = err_msg.lower()
            # Resetear contador de errores consecutivos de Deriv (evita 1008)
            req_counter[0] += 1
            await ws_request(ws, {"ping": 1}, req_counter[0])
            if debug_log and attempt == 0:
                logger.info("Debug proposal %s (%d%s %s): %s", symbol, duration, duration_unit, barrier_str, err_msg)
            # Si Deriv rechaza la duración/unidad (no existe ONETOUCH en ticks), salir de inmediato
            if any(k in low_msg for k in ("duration", "not offered", "not available", "invalid", "minimum", "tick", "trading is not")):
                if "barrier" not in low_msg and "close" not in low_msg and "far" not in low_msg:
                    return None, err_msg
            if any(k in low_msg for k in ("close", "small", "greater", "higher")):
                low = mid * 1.15
            else:
                high = mid * 0.70
            continue

        prop = resp.get("proposal", {})
        ask = float(prop.get("ask_price", 10.0))
        payout = float(prop.get("payout", 0.0))
        if ask <= 0:
            continue
        ratio = (payout - ask) / ask
        if best_ratio is None or abs(ratio - target_payout) < abs(best_ratio - target_payout):
            best_offset, best_ratio = mid, ratio
        if abs(ratio - target_payout) <= 0.05 and ratio >= target_payout - 0.10:
            break
        if ratio < target_payout:
            low = mid
        else:
            high = mid

    if best_offset is None or best_ratio is None:
        return None, last_err or "Sin cotización"
    return (best_offset / spot, best_ratio), "OK"


async def fetch_historical_ticks(ws, symbol: str, needed: int, req_counter: List[int]) -> Tuple[np.ndarray, np.ndarray, int]:
    all_times: List[int] = []
    all_prices: List[float] = []
    end_ts = "latest"
    pip_size = 4

    while len(all_prices) < needed:
        batch = min(5000, needed - len(all_prices))
        req_counter[0] += 1
        resp = await ws_request(
            ws,
            {
                "ticks_history": symbol,
                "count": batch,
                "end": end_ts,
                "style": "ticks",
            },
            req_counter[0],
        )
        if "pip_size" in resp:
            pip_size = int(resp["pip_size"])
        hist = resp.get("history", {})
        times = hist.get("times", [])
        prices = hist.get("prices", [])
        if not times or not prices:
            break
        all_times = [int(t) for t in times] + all_times
        all_prices = [float(x) for x in prices] + all_prices
        first_t = int(times[0])
        if end_ts != "latest" and first_t >= int(end_ts):
            break
        end_ts = str(first_t - 1)
        await asyncio.sleep(0.10)

    # Deduplicar por timestamp preservando orden
    seen = set()
    clean_t, clean_p = [], []
    for t, pr in zip(all_times, all_prices):
        if t not in seen:
            seen.add(t)
            clean_t.append(t)
            clean_p.append(pr)

    return np.array(clean_t[-needed:], dtype=np.int64), np.array(clean_p[-needed:], dtype=float), pip_size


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


async def run_lab_ticks():
    logger.info(
        "Iniciando Laboratorio Touch Ticks (2:1) + 6 Gestiones de Riesgo | Ticks/mercado: %d | Pago objetivo: %.2fx",
        TICKS_PER_MARKET, TARGET_PAYOUT,
    )
    req_counter = [0]

    # Acumuladores por (dur_label, strat_name)
    totals: Dict[Tuple[str, str], list] = defaultdict(lambda: [0, 0, 0.0, 0.0])  # w, l, pnl_10, sum_ratio
    all_outcomes: Dict[Tuple[str, str], List[Tuple[int, bool, float]]] = defaultdict(list)
    cal_rows: List[list] = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym_idx, sym in enumerate(SYMBOLS):
            epochs, prices, pip_size = await fetch_historical_ticks(ws, sym, TICKS_PER_MARKET, req_counter)
            if len(prices) < 500:
                logger.warning("Pocos ticks para %s (%d); saltando", sym, len(prices))
                continue

            spot = float(prices[-1])
            tick_std = float(np.std(np.diff(prices[-500:])))
            avg_dt = float(np.median(np.diff(epochs[-500:])))  # ~1.0s en 1HZ, ~2.0s en R_
            ticks_per_min = max(10, int(round(60.0 / max(0.5, avg_dt))))

            # 1) Probar calibración real en vivo para 5t, 7t, 10t
            accepted_durs: List[Tuple[str, int, float, float]] = []  # (label, dur_ticks, barrier_pct, ratio)
            for d_t in TICK_DURATIONS:
                cal, status = await calibrate_onetouch_duration(
                    ws, sym, d_t, "t", spot, pip_size, tick_std, TARGET_PAYOUT, req_counter, debug_log=(sym_idx == 0)
                )
                if cal:
                    bpct, ratio = cal
                    accepted_durs.append((f"{d_t} ticks", d_t, bpct, ratio))
                    cal_rows.append([sym, f"{d_t} ticks", len(prices), round(bpct * 100, 4), round(ratio, 2), "OK"])
                else:
                    cal_rows.append([sym, f"{d_t} ticks", len(prices), "-", "-", f"Rechazado: {status[:70]}"])
                    # Si Deriv rechaza ticks por completo, no insistir con más duraciones en ticks
                    low_st = status.lower()
                    if any(k in low_st for k in ("tick", "duration", "not offered", "not available", "minimum")):
                        break

            # Si Deriv no permite ONETOUCH en ticks para este índice, probar automáticamente 1m y 2m (mínimo real)
            if not accepted_durs:
                for mins in (1, 2):
                    cal_m, status_m = await calibrate_onetouch_duration(
                        ws, sym, mins, "m", spot, pip_size, tick_std, TARGET_PAYOUT, req_counter, debug_log=(sym_idx == 0)
                    )
                    if cal_m:
                        bpct, ratio = cal_m
                        dur_t = ticks_per_min * mins
                        accepted_durs.append((f"{mins}m (mín Deriv)", dur_t, bpct, ratio))
                        cal_rows.append([sym, f"{mins}m (~{dur_t}t)", len(prices), round(bpct * 100, 4), round(ratio, 2), f"Fallback {mins}m OK"])
                        break
                    else:
                        cal_rows.append([sym, f"{mins}m", len(prices), "-", "-", f"Rechazado: {status_m[:70]}"])
                if not accepted_durs:
                    continue

            logger.info("%s | %d ticks | Duraciones activas: %s", sym, len(prices), [x[0] for x in accepted_durs])

            # 2) Generar señales de las 12 estrategias sobre los ticks reales
            signals_map = build_all_tick_signals(prices)

            for dur_label, dur_ticks, bpct, ratio in accepted_durs:
                for s_name, sigs in signals_map.items():
                    w, lo, outs = simulate_ticks(epochs, prices, sigs, dur_ticks, bpct, ratio)
                    tot = w + lo
                    pnl_10 = round(w * (10.0 * ratio) - lo * 10.0, 2)
                    acc = totals[(dur_label, s_name)]
                    acc[0] += w
                    acc[1] += lo
                    acc[2] += pnl_10
                    acc[3] += ratio * tot
                    all_outcomes[(dur_label, s_name)].extend(outs)

    # ============================================================
    # TABLA 1: RANKING TICKS (2:1)
    # ============================================================
    ranking_rows = []
    for (dur_label, s_name), (w, lo, pnl_10, sum_r) in totals.items():
        tot = w + lo
        if tot == 0:
            continue
        avg_r = sum_r / tot
        eq_wr = round((1.0 / (1.0 + avg_r)) * 100.0, 2)
        wr = round((w / tot) * 100.0, 2)
        ev = round(pnl_10 / (tot * 10.0), 4)
        verdict = "RENTABLE" if ev > 0.02 else ("NEUTRAL" if ev >= -0.03 else "NEGATIVA")
        ranking_rows.append([
            dur_label, s_name, f"{avg_r:.2f}:1", tot, w, lo, wr, eq_wr, ev, round(pnl_10, 2), verdict
        ])
    ranking_rows.sort(key=lambda r: r[8], reverse=True)

    logger.info("=== TOP 15 RANKING TOUCH TICKS (2:1) ===")
    for r in ranking_rows[:15]:
        logger.info("[%s] %s | Trades: %d | WR: %.2f%% (eq %.2f%%) | EV: %+.4f | P&L($10): %+.2f | %s",
                    r[0], r[1], r[3], r[6], r[7], r[8], r[9], r[10])

    push_tab(
        "Ranking Ticks (2:1)",
        [
            "Duración", "Estrategia", "Pago Real", "Total Trades", "Ganadas", "Perdidas",
            "% Acierto", "Equilibrio (%)", "Expectativa ($/$1)", "P&L ($10 fijo)", "Veredicto",
        ],
        ranking_rows,
    )

    # ============================================================
    # TABLA 2: COMPARATIVA 6 GESTIONES DE RIESGO (Top 3 + Baseline)
    # ============================================================
    risk_rows = []
    plans = [
        ("fixed", "1. Stake Fijo ($10 | Stop -$50 | Meta +$50)"),
        ("ladder4_actual", "2. Escalera 4 Pasos BE + Trailing Actual"),
        ("ladder5", "3. Escalera 5 Pasos BE (2:1) + Trailing Progresivo"),
        ("ladder4_prot", "4. Escalera 4 Pasos BE + Trailing Protector (+$25->+$10)"),
        ("paroli", "5. Anti-Martingala / Paroli (Base $10 -> $20)"),
        ("dalembert", "6. D'Alembert Suave (Base $8, +/-$4)"),
    ]

    # Seleccionar Top 3 (sin contar Baseline) + Baseline de la mejor duración
    selected_keys = []
    for r in ranking_rows:
        if "Baseline" not in r[1] and r[3] >= 200:
            selected_keys.append((r[0], r[1]))
            if len(selected_keys) >= 3:
                break
    if selected_keys:
        best_dur = selected_keys[0][0]
        base_key = (best_dur, "12. [Baseline] Aleatoria (Medir Spread)")
        if base_key in all_outcomes:
            selected_keys.append(base_key)

    for dur_label, s_name in selected_keys:
        outs = sorted(all_outcomes[(dur_label, s_name)], key=lambda x: x[0])
        for plan_id, plan_label in plans:
            res = simulate_risk_plan(outs, plan_id, risk=50.0, meta=50.0)
            risk_rows.append([
                dur_label,
                s_name,
                plan_label,
                res["sessions"],
                res["win_pct"],
                res["be_pct"],
                res["loss_pct"],
                res["pnl"],
                res["max_dd"],
                res["best"],
            ])

    push_tab(
        "Comparativa Gestión Riesgo",
        [
            "Duración", "Estrategia", "Gestión de Riesgo", "Sesiones",
            "% Ganadas", "% Break-Even ($0)", "% Perdidas (-$50)",
            "P&L Total ($)", "Drawdown Máx ($)", "Mejor Sesión ($)",
        ],
        risk_rows,
    )

    push_tab(
        "Calibración Ticks",
        ["Mercado", "Duración", "Ticks Analizados", "Barrera Real (%)", "Pago Real (x)", "Estado Deriv"],
        cal_rows,
    )


if __name__ == "__main__":
    asyncio.run(run_lab_ticks())
