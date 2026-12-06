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
logger = logging.getLogger("deriv_lab_liquidez")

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
# INDICADORES BASE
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


def rolling_max_prev(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(window, n):
        out[i] = np.max(arr[i - window:i])
    return out


def rolling_min_prev(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(window, n):
        out[i] = np.min(arr[i - window:i])
    return out


# ============================================================
# DETECTOR DE ZONAS DE LIQUIDEZ EN 1m (>=2 REBOTES CON MECHA)
# SIN LOOKAHEAD (pivote en k confirmado en k + pivot_r)
# ============================================================
def detect_liquidity_zones_and_sniper(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
    min_touches: int = 2,
    lookback: int = 60,
    sweep_atr: float = 0.0,
    pivot_l: int = 2,
    pivot_r: int = 2,
) -> Tuple[List[Tuple[int, str, float]], np.ndarray, np.ndarray]:
    """
    Construye zonas de techos/suelos en 1m con >= min_touches pivotes con mecha.
    Retorna:
      - sniper_signals: lista de (idx, direction, entry_price) cuando la vela idx toca el extremo exacto
      - active_res_level: array con el nivel de techo de liquidez activo en cada vela (para Vela Ahogada)
      - active_sup_level: array con el nivel de suelo de liquidez activo en cada vela
    """
    n = len(c)
    sniper_signals: List[Tuple[int, str, float]] = []
    active_res = np.full(n, np.nan)
    active_sup = np.full(n, np.nan)

    # Cada zona: {"level": float, "extreme": float, "touches": int, "last_idx": int, "used_until": int}
    res_zones: List[dict] = []
    sup_zones: List[dict] = []

    for i in range(max(20, pivot_l + pivot_r + 1), n - 3):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue

        # 1) Confirmar pivote en k = i - pivot_r (solo usando velas cerradas hasta i-1)
        k = i - pivot_r - 1
        if k >= pivot_l:
            ak = atr[k]
            if not np.isnan(ak) and ak > 0:
                rng_k = h[k] - l[k]
                if rng_k > 0:
                    up_wick = h[k] - max(o[k], c[k])
                    dn_wick = min(o[k], c[k]) - l[k]

                    # Swing High con mecha superior visible
                    if up_wick / rng_k >= 0.20 and h[k] == np.max(h[k - pivot_l:k + pivot_r + 1]):
                        tol = ak * 0.45
                        matched = False
                        for z in res_zones:
                            if abs(h[k] - z["level"]) <= tol:
                                z["touches"] += 1
                                z["extreme"] = max(z["extreme"], h[k])
                                z["level"] = (z["level"] + h[k]) / 2.0
                                z["last_idx"] = k
                                matched = True
                                break
                        if not matched:
                            res_zones.append({
                                "level": h[k],
                                "extreme": h[k],
                                "touches": 1,
                                "last_idx": k,
                                "used_until": -1,
                            })

                    # Swing Low con mecha inferior visible
                    if dn_wick / rng_k >= 0.20 and l[k] == np.min(l[k - pivot_l:k + pivot_r + 1]):
                        tol = ak * 0.45
                        matched = False
                        for z in sup_zones:
                            if abs(l[k] - z["level"]) <= tol:
                                z["touches"] += 1
                                z["extreme"] = min(z["extreme"], l[k])
                                z["level"] = (z["level"] + l[k]) / 2.0
                                z["last_idx"] = k
                                matched = True
                                break
                        if not matched:
                            sup_zones.append({
                                "level": l[k],
                                "extreme": l[k],
                                "touches": 1,
                                "last_idx": k,
                                "used_until": -1,
                            })

        # 2) Limpiar zonas viejas o rotas con cierre previo fuerte
        prev_c = c[i - 1]
        res_zones = [
            z for z in res_zones
            if (i - z["last_idx"]) <= lookback and prev_c <= z["extreme"] + a * 0.6
        ]
        sup_zones = [
            z for z in sup_zones
            if (i - z["last_idx"]) <= lookback and prev_c >= z["extreme"] - a * 0.6
        ]

        # 3) Registrar zona válida más cercana para referencia (Vela Ahogada en zona)
        valid_res = [z for z in res_zones if z["touches"] >= min_touches]
        valid_sup = [z for z in sup_zones if z["touches"] >= min_touches]

        if valid_res:
            best_r = min(valid_res, key=lambda z: abs(z["extreme"] - o[i]))
            active_res[i] = best_r["extreme"]
        if valid_sup:
            best_s = min(valid_sup, key=lambda z: abs(z["extreme"] - o[i]))
            active_sup[i] = best_s["extreme"]

        # 4) Verificar toque exacto SNIPER dentro de la vela i
        fired = False
        for z in valid_res:
            if i <= z["used_until"]:
                continue
            trigger = z["extreme"] + a * sweep_atr
            # El precio viene desde abajo y toca el extremo exacto de la mecha
            if o[i] < trigger and h[i] >= trigger:
                sniper_signals.append((i, "DOWN", trigger))
                z["used_until"] = i + 5
                fired = True
                break

        if not fired:
            for z in valid_sup:
                if i <= z["used_until"]:
                    continue
                trigger = z["extreme"] - a * sweep_atr
                # El precio viene desde arriba y toca el extremo exacto de la mecha
                if o[i] > trigger and l[i] <= trigger:
                    sniper_signals.append((i, "UP", trigger))
                    z["used_until"] = i + 5
                    break

    return sniper_signals, active_res, active_sup


# ============================================================
# DETECTOR DE VELA AHOGADA (EXACTA COMO LA IMAGEN DEL USUARIO)
# Techo: impulso alcista -> primera vela ROJA con cuerpo pequeño arriba y mecha inferior larga (>=2x cuerpo) -> Touch DOWN
# Suelo: impulso bajista -> primera vela VERDE con cuerpo pequeño abajo y mecha superior larga (>=2x cuerpo) -> Touch UP
# ============================================================
def is_vela_ahogada_bearish(o, h, l, c, i: int, atr_val: float, require_color: bool = True) -> bool:
    rng = h[i] - l[i]
    if rng < atr_val * 0.6 or rng <= 0:
        return False
    if require_color and c[i] >= o[i]:
        return False
    body = abs(c[i] - o[i])
    if body <= 0:
        return False
    upper_wick = h[i] - max(o[i], c[i])
    lower_wick = min(o[i], c[i]) - l[i]
    # Cuerpo pequeño arriba, mecha superior mínima, mecha inferior larga (>= 2x cuerpo y >= 55% del rango)
    if (body / rng) > 0.38:
        return False
    if (upper_wick / rng) > 0.18:
        return False
    if lower_wick < body * 1.8 or (lower_wick / rng) < 0.52:
        return False
    # Impulso alcista previo: al menos 2 de las últimas 3 velas verdes y subiendo
    greens = sum(1 for j in (i - 1, i - 2, i - 3) if c[j] > o[j])
    if greens < 2 or c[i - 1] <= c[i - 4]:
        return False
    return True


def is_vela_ahogada_bullish(o, h, l, c, i: int, atr_val: float, require_color: bool = True) -> bool:
    rng = h[i] - l[i]
    if rng < atr_val * 0.6 or rng <= 0:
        return False
    if require_color and c[i] <= o[i]:
        return False
    body = abs(c[i] - o[i])
    if body <= 0:
        return False
    upper_wick = h[i] - max(o[i], c[i])
    lower_wick = min(o[i], c[i]) - l[i]
    # Cuerpo pequeño abajo, mecha inferior mínima, mecha superior larga
    if (body / rng) > 0.38:
        return False
    if (lower_wick / rng) > 0.18:
        return False
    if upper_wick < body * 1.8 or (upper_wick / rng) < 0.52:
        return False
    # Impulso bajista previo: al menos 2 de las últimas 3 velas rojas y bajando
    reds = sum(1 for j in (i - 1, i - 2, i - 3) if c[j] < o[j])
    if reds < 2 or c[i - 1] >= c[i - 4]:
        return False
    return True


def strat_vela_ahogada_sr30(o, h, l, c, ind, require_color: bool = True, rsi_filter: bool = False):
    sigs = []
    atr = ind["atr14"]
    hh30, ll30 = ind["hh30"], ind["ll30"]
    rsi = ind["rsi14"]
    for i in range(40, len(c) - 3):
        a = atr[i]
        if np.isnan(a) or a <= 0 or np.isnan(hh30[i]) or np.isnan(rsi[i]):
            continue
        # En zona importante de techo (cerca o tocando máximo de 30 velas)
        if h[i] >= hh30[i] - a * 0.35 and is_vela_ahogada_bearish(o, h, l, c, i, a, require_color):
            if (not rsi_filter) or rsi[i] >= 62.0:
                sigs.append((i, "DOWN", c[i]))
        # En zona importante de suelo
        elif l[i] <= ll30[i] + a * 0.35 and is_vela_ahogada_bullish(o, h, l, c, i, a, require_color):
            if (not rsi_filter) or rsi[i] <= 38.0:
                sigs.append((i, "UP", c[i]))
    return sigs


def strat_vela_ahogada_liq_zone(o, h, l, c, ind, active_res, active_sup):
    sigs = []
    atr = ind["atr14"]
    for i in range(40, len(c) - 3):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        if not np.isnan(active_res[i]) and abs(h[i] - active_res[i]) <= a * 0.5:
            if is_vela_ahogada_bearish(o, h, l, c, i, a, require_color=True):
                sigs.append((i, "DOWN", c[i]))
                continue
        if not np.isnan(active_sup[i]) and abs(l[i] - active_sup[i]) <= a * 0.5:
            if is_vela_ahogada_bullish(o, h, l, c, i, a, require_color=True):
                sigs.append((i, "UP", c[i]))
    return sigs


def strat_marubozu_ref(o, h, l, c, ind):
    sigs = []
    atr = ind["atr14"]
    e20 = ind["ema20"]
    for i in range(40, len(c) - 3):
        a = atr[i]
        if np.isnan(a) or a <= 0 or np.isnan(e20[i]):
            continue
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        body = abs(c[i] - o[i])
        if rng > a * 1.8 and (body / rng) >= 0.75:
            if c[i] > o[i] and c[i] > e20[i]:
                sigs.append((i, "UP", c[i]))
            elif c[i] < o[i] and c[i] < e20[i]:
                sigs.append((i, "DOWN", c[i]))
    return sigs


# ============================================================
# SIMULADORES (CIERRE EXACTO 2m vs SNIPER INTRA-VELA)
# ============================================================
def simulate_close_signals(
    highs: np.ndarray,
    lows: np.ndarray,
    signals: List[Tuple[int, str, float]],
    barrier_pct: float,
) -> Tuple[int, int]:
    """Entrada al cierre de la vela idx -> verifica exactamente velas idx+1 e idx+2 (2m exactos)."""
    wins, losses = 0, 0
    last_exit = -1
    for idx, direction, entry in signals:
        if idx <= last_exit or idx + 2 >= len(highs):
            continue
        dist = entry * barrier_pct
        if direction == "UP":
            touched = (highs[idx + 1] >= entry + dist) or (highs[idx + 2] >= entry + dist)
        else:
            touched = (lows[idx + 1] <= entry - dist) or (lows[idx + 2] <= entry - dist)
        if touched:
            wins += 1
        else:
            losses += 1
        last_exit = idx + 2
    return wins, losses


def simulate_sniper_signals(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: List[Tuple[int, str, float]],
    barrier_pct: float,
    include_candle_plus2: bool = False,
) -> Tuple[int, int]:
    """
    Entrada intra-vela en 'entry' durante la vela idx.
    Para evitar cualquier trampa (no saber si high[idx] ocurrió antes o después que low[idx]):
      - Siempre verificamos close[idx] (garantizado posterior al toque) + vela completa idx+1 (~1.5m estricto).
      - Si include_candle_plus2=True, también verificamos vela idx+2 (~2.0-2.5m).
    """
    wins, losses = 0, 0
    last_exit = -1
    for idx, direction, entry in signals:
        if idx <= last_exit or idx + 2 >= len(highs):
            continue
        dist = entry * barrier_pct
        if direction == "UP":
            target = entry + dist
            touched = (closes[idx] >= target) or (highs[idx + 1] >= target)
            if include_candle_plus2 and not touched:
                touched = highs[idx + 2] >= target
        else:
            target = entry - dist
            touched = (closes[idx] <= target) or (lows[idx + 1] <= target)
            if include_candle_plus2 and not touched:
                touched = lows[idx + 2] <= target

        if touched:
            wins += 1
        else:
            losses += 1
        last_exit = idx + (2 if include_candle_plus2 else 1)
    return wins, losses


# ============================================================
# CLIENTE DERIV (CALIBRACIÓN REAL + 30 DÍAS)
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
        first_epoch = int(chunk[0]["epoch"])
        if end_ts != "latest" and first_epoch >= int(end_ts):
            break
        end_ts = str(first_epoch - 60)
        await asyncio.sleep(0.12)

    dedup = {}
    for c in all_candles:
        dedup[int(c["epoch"])] = c
    ordered = [dedup[k] for k in sorted(dedup.keys())]
    return ordered[-needed:]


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


async def run_lab_liquidez():
    logger.info(
        "Iniciando Laboratorio Liquidez Sniper & Vela Ahogada | Días: %d | Pago objetivo: %.2f:1",
        DAYS_HISTORY, TARGET_PAYOUT,
    )
    req_counter = [0]

    strat_names = [
        "1. Sniper Liquidez 1m (>=2 mechas, 60m) [Estricto ~1.5m]",
        "2. Sniper Liquidez 1m (>=2 mechas, 60m) [Ventana ~2m]",
        "3. Sniper Liquidez 1m (>=3 mechas, 120m) [Estricto ~1.5m]",
        "4. Sniper Liquidez 1m (>=2 mechas + Barrido 0.15 ATR) [Estricto]",
        "5. Vela Ahogada (Exacta) en Zona S/R 30v [Cierre 2m]",
        "6. Vela Ahogada (Exacta) en Zona Liquidez >=2 mechas [Cierre 2m]",
        "7. Vela Ahogada (Exacta) + RSI Extremo [Cierre 2m]",
        "8. Vela Ahogada (Cualquier color) en S/R 30v [Cierre 2m]",
        "9. [Referencia] Marubozu + EMA(20) [Cierre 2m]",
    ]
    totals = {n: [0, 0, 0.0, 0.0] for n in strat_names}  # w, l, pnl_10, sum_ratio
    market_rows = []
    cal_rows = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym in SYMBOLS:
            cal = await calibrate_live_barrier_pct(ws, sym, TARGET_PAYOUT, req_counter)
            if not cal:
                logger.warning("Sin calibración para %s; saltando", sym)
                continue
            barrier_pct, actual_ratio = cal
            candles = await fetch_historical_candles(ws, sym, DAYS_HISTORY, req_counter)
            logger.info("%s | Velas: %d | Barrera: %.4f%% (pago %.2fx)", sym, len(candles), barrier_pct * 100, actual_ratio)
            cal_rows.append([sym, len(candles), round(barrier_pct * 100, 4), round(actual_ratio, 2)])

            o = np.array([float(c["open"]) for c in candles], dtype=float)
            h = np.array([float(c["high"]) for c in candles], dtype=float)
            l = np.array([float(c["low"]) for c in candles], dtype=float)
            c = np.array([float(c["close"]) for c in candles], dtype=float)

            atr14 = atr_series(h, l, c, 14)
            ind = {
                "atr14": atr14,
                "ema20": ema(c, 20),
                "rsi14": rsi_series(c, 14),
                "hh30": rolling_max_prev(h, 30),
                "ll30": rolling_min_prev(l, 30),
            }

            # Detectar zonas de liquidez y señales Sniper
            sniper_2t, active_res_2t, active_sup_2t = detect_liquidity_zones_and_sniper(
                o, h, l, c, atr14, min_touches=2, lookback=60, sweep_atr=0.0
            )
            sniper_3t, _, _ = detect_liquidity_zones_and_sniper(
                o, h, l, c, atr14, min_touches=3, lookback=120, sweep_atr=0.0
            )
            sniper_sweep, _, _ = detect_liquidity_zones_and_sniper(
                o, h, l, c, atr14, min_touches=2, lookback=60, sweep_atr=0.15
            )

            # Evaluar todas las estrategias
            results_sym = {
                strat_names[0]: simulate_sniper_signals(h, l, c, sniper_2t, barrier_pct, include_candle_plus2=False),
                strat_names[1]: simulate_sniper_signals(h, l, c, sniper_2t, barrier_pct, include_candle_plus2=True),
                strat_names[2]: simulate_sniper_signals(h, l, c, sniper_3t, barrier_pct, include_candle_plus2=False),
                strat_names[3]: simulate_sniper_signals(h, l, c, sniper_sweep, barrier_pct, include_candle_plus2=False),
                strat_names[4]: simulate_close_signals(h, l, strat_vela_ahogada_sr30(o, h, l, c, ind, True, False), barrier_pct),
                strat_names[5]: simulate_close_signals(h, l, strat_vela_ahogada_liq_zone(o, h, l, c, ind, active_res_2t, active_sup_2t), barrier_pct),
                strat_names[6]: simulate_close_signals(h, l, strat_vela_ahogada_sr30(o, h, l, c, ind, True, True), barrier_pct),
                strat_names[7]: simulate_close_signals(h, l, strat_vela_ahogada_sr30(o, h, l, c, ind, False, False), barrier_pct),
                strat_names[8]: simulate_close_signals(h, l, strat_marubozu_ref(o, h, l, c, ind), barrier_pct),
            }

            for name, (w, lo) in results_sym.items():
                tot = w + lo
                pnl_10 = round(w * (10.0 * actual_ratio) - lo * 10.0, 2)
                totals[name][0] += w
                totals[name][1] += lo
                totals[name][2] += pnl_10
                totals[name][3] += actual_ratio * tot
                if tot >= 15:
                    wr = round((w / tot) * 100.0, 2)
                    ev = round((w * actual_ratio - lo) / tot, 4)
                    market_rows.append([name, sym, tot, round(tot / DAYS_HISTORY, 1), w, lo, wr, ev, pnl_10])

    ranking_rows = []
    for name, (w, lo, pnl_10, sum_ratio) in totals.items():
        tot = w + lo
        avg_r = (sum_ratio / tot) if tot > 0 else TARGET_PAYOUT
        eq_wr = round((1.0 / (1.0 + avg_r)) * 100.0, 2)
        wr = round((w / tot) * 100.0, 2) if tot > 0 else 0.0
        ev = round(pnl_10 / (tot * 10.0), 4) if tot > 0 else 0.0
        verdict = "RENTABLE" if ev > 0.02 else ("NEUTRAL" if ev >= -0.03 else "NEGATIVA")
        ranking_rows.append([
            name, f"{avg_r:.2f}:1", tot, round(tot / DAYS_HISTORY, 1), w, lo, wr, eq_wr, ev, round(pnl_10, 2), verdict
        ])
    ranking_rows.sort(key=lambda r: r[8], reverse=True)

    logger.info("=== RANKING LIQUIDEZ SNIPER & VELA AHOGADA (%d días) ===", DAYS_HISTORY)
    for r in ranking_rows:
        logger.info("%s | Trades: %d (%.1f/día) | WR: %.2f%% (eq %.2f%%) | EV: %+.4f | P&L($10): %+.2f | %s",
                    r[0], r[2], r[3], r[6], r[7], r[8], r[9], r[10])

    push_tab(
        "Ranking Liquidez & Ahogada",
        [
            "Estrategia", "Pago Real Prom", "Total Trades", "Señales/Día", "Ganadas", "Perdidas",
            "% Acierto", "Equilibrio (%)", "Expectativa ($/$1)", "P&L ($10 fijo)", "Veredicto",
        ],
        ranking_rows,
    )

    market_rows.sort(key=lambda r: r[7], reverse=True)
    push_tab(
        "Top Liquidez x Mercado",
        ["Estrategia", "Mercado", "Trades", "Señales/Día", "Ganadas", "Perdidas", "% Acierto", "Expectativa ($/$1)", "P&L ($10 fijo)"],
        market_rows[:40],
    )


if __name__ == "__main__":
    asyncio.run(run_lab_liquidez())
