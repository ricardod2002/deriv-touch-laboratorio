import asyncio
import json
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import requests
import websockets

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_lab")

DERIV_WS_URL = "wss://api.derivws.com/trading/v1/options/ws/public"
SYMBOLS = [
    "R_10", "R_25", "R_50", "R_75", "R_100",
    "1HZ10V", "1HZ25V", "1HZ50V", "1HZ75V", "1HZ100V",
]

DAYS_HISTORY = int(os.getenv("DAYS_HISTORY", "14"))
TARGET_PAYOUT = float(os.getenv("TARGET_PAYOUT", "1.60"))
APPS_SCRIPT_URL = os.getenv("APPS_SCRIPT_URL", "")
APPS_SCRIPT_SECRET = os.getenv("APPS_SCRIPT_SECRET", "")
CCS_TZ = timezone(timedelta(hours=-4))


# --- Indicadores vectorizados rápidos ---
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
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    out[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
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


# --- Cliente Deriv para calibrar barrera real + descargar velas históricas ---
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
    """Consulta la barrera real de Deriv en vivo para ONETOUCH 2m y devuelve (barrier_pct, actual_ratio)."""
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
    pip_size = int(hist.get("pip_size", 2))
    spot = float(candles[-1]["close"])
    recent_range = max(float(c["high"]) for c in candles) - min(float(c["low"]) for c in candles)
    min_step = 10 ** (-pip_size)

    base = max(recent_range * 0.25, spot * 0.0005, min_step * 5)
    low_off = max(base * 0.10, min_step)
    high_off = base * 4.5

    best_pct = None
    best_ratio = None
    best_diff = float("inf")

    for _ in range(9):
        mid = round((low_off + high_off) / 2.0, pip_size)
        if mid <= 0:
            mid = min_step
        req_counter[0] += 1
        resp = await ws_request(
            ws,
            {
                "proposal": 1,
                "amount": 10,
                "basis": "stake",
                "contract_type": "ONETOUCH",
                "currency": "USD",
                "duration": 2,
                "duration_unit": "m",
                "underlying_symbol": symbol,
                "barrier": f"+{mid:.{pip_size}f}",
            },
            req_counter[0],
        )
        if "error" in resp:
            err = resp["error"].get("message", "").lower()
            if any(k in err for k in ("too close", "greater", "minimum", "at least")):
                low_off = mid * 1.3
                if low_off >= high_off:
                    high_off = low_off * 2.5
            else:
                high_off = mid * 0.7
            continue

        prop = resp["proposal"]
        ask = float(prop["ask_price"])
        payout = float(prop["payout"])
        net_ratio = (payout - ask) / ask if ask > 0 else 0.0
        prop_spot = float(prop.get("spot", spot))
        diff = abs(net_ratio - target_payout)

        if diff < best_diff:
            best_diff = diff
            best_pct = mid / prop_spot
            best_ratio = net_ratio

        if diff <= 0.05:
            break
        if net_ratio < target_payout:
            low_off = mid
            if high_off - low_off < min_step * 2:
                high_off = mid * 1.8
        else:
            high_off = mid

    if best_pct is None:
        return None
    return best_pct, best_ratio


async def fetch_historical_candles(
    ws, symbol: str, days: int, req_counter: List[int]
) -> List[dict]:
    needed = days * 1440
    all_candles: List[dict] = []
    end_ts: object = "latest"

    while len(all_candles) < needed:
        batch_size = min(4500, needed - len(all_candles))
        req_counter[0] += 1
        resp = await ws_request(
            ws,
            {
                "ticks_history": symbol,
                "adjust_start_time": 1,
                "count": batch_size,
                "end": end_ts,
                "granularity": 60,
                "style": "candles",
            },
            req_counter[0],
        )
        batch = resp.get("candles", [])
        if not batch:
            break
        all_candles = batch + all_candles
        end_ts = int(batch[0]["epoch"]) - 1
        await asyncio.sleep(0.15)

    # Deduplicar por epoch y ordenar
    seen = set()
    unique = []
    for c in all_candles:
        ep = int(c["epoch"])
        if ep not in seen:
            seen.add(ep)
            unique.append(c)
    unique.sort(key=lambda x: int(x["epoch"]))
    return unique


# --- Evaluador de estrategias ---
def build_strategies() -> Dict[str, Callable]:
    def s_bb25_rsi14(o, h, l, c, ind):
        up, _, lo = ind["bb25"]
        r = ind["rsi14"]
        sig = np.zeros(len(c), dtype=int)
        sig[(c <= lo) & (r <= 25)] = 1
        sig[(c >= up) & (r >= 75)] = -1
        return sig

    def s_bb20_rsi14(o, h, l, c, ind):
        up, _, lo = ind["bb20"]
        r = ind["rsi14"]
        sig = np.zeros(len(c), dtype=int)
        sig[(c <= lo) & (r <= 30)] = 1
        sig[(c >= up) & (r >= 70)] = -1
        return sig

    def s_bb25_rsi7(o, h, l, c, ind):
        up, _, lo = ind["bb25"]
        r = ind["rsi7"]
        sig = np.zeros(len(c), dtype=int)
        sig[(c <= lo) & (r <= 18)] = 1
        sig[(c >= up) & (r >= 82)] = -1
        return sig

    def s_donchian30_rechazo(o, h, l, c, ind):
        n = len(c)
        sig = np.zeros(n, dtype=int)
        for i in range(31, n - 2):
            rng = h[i] - l[i]
            if rng <= 0:
                continue
            prev_low = np.min(l[i - 30:i])
            prev_high = np.max(h[i - 30:i])
            lower_wick = min(o[i], c[i]) - l[i]
            upper_wick = h[i] - max(o[i], c[i])
            if l[i] <= prev_low and (lower_wick / rng) >= 0.45:
                sig[i] = 1
            elif h[i] >= prev_high and (upper_wick / rng) >= 0.45:
                sig[i] = -1
        return sig

    def s_3velas_agotamiento(o, h, l, c, ind):
        n = len(c)
        atr = ind["atr14"]
        r = ind["rsi14"]
        sig = np.zeros(n, dtype=int)
        for i in range(20, n - 2):
            if np.isnan(atr[i]) or np.isnan(r[i]) or atr[i] <= 0:
                continue
            red3 = (c[i] < o[i]) and (c[i - 1] < o[i - 1]) and (c[i - 2] < o[i - 2])
            grn3 = (c[i] > o[i]) and (c[i - 1] > o[i - 1]) and (c[i - 2] > o[i - 2])
            move = abs(c[i] - o[i - 2])
            if red3 and move >= 2.2 * atr[i] and r[i] <= 28:
                sig[i] = 1
            elif grn3 and move >= 2.2 * atr[i] and r[i] >= 72:
                sig[i] = -1
        return sig

    def s_ruptura_donchian15_ema20(o, h, l, c, ind):
        n = len(c)
        e20 = ind["ema20"]
        sig = np.zeros(n, dtype=int)
        for i in range(25, n - 2):
            if np.isnan(e20[i]):
                continue
            if c[i] > np.max(h[i - 15:i]) and c[i] > e20[i]:
                sig[i] = 1
            elif c[i] < np.min(l[i - 15:i]) and c[i] < e20[i]:
                sig[i] = -1
        return sig

    def s_ruptura_donchian20_ema50(o, h, l, c, ind):
        n = len(c)
        e50 = ind["ema50"]
        sig = np.zeros(n, dtype=int)
        for i in range(55, n - 2):
            if np.isnan(e50[i]):
                continue
            if c[i] > np.max(h[i - 20:i]) and c[i] > e50[i]:
                sig[i] = 1
            elif c[i] < np.min(l[i - 20:i]) and c[i] < e50[i]:
                sig[i] = -1
        return sig

    def s_bb_squeeze_explosion(o, h, l, c, ind):
        up, mid, lo = ind["bb20"]
        width = (up - lo) / np.where(mid > 0, mid, np.nan)
        n = len(c)
        sig = np.zeros(n, dtype=int)
        for i in range(45, n - 2):
            if np.isnan(width[i]):
                continue
            min_w = np.nanmin(width[i - 20:i])
            # Venía comprimido en la vela anterior y ahora rompe fuerte la banda
            if width[i - 1] <= min_w * 1.05:
                if c[i] > up[i]:
                    sig[i] = 1
                elif c[i] < lo[i]:
                    sig[i] = -1
        return sig

    def s_marubozu_continuacion(o, h, l, c, ind):
        atr = ind["atr14"]
        e20 = ind["ema20"]
        n = len(c)
        sig = np.zeros(n, dtype=int)
        for i in range(25, n - 2):
            if np.isnan(atr[i]) or np.isnan(e20[i]) or atr[i] <= 0:
                continue
            rng = h[i] - l[i]
            body = abs(c[i] - o[i])
            if rng >= 1.8 * atr[i] and (body / rng) >= 0.75:
                if c[i] > o[i] and c[i] > e20[i]:
                    sig[i] = 1
                elif c[i] < o[i] and c[i] < e20[i]:
                    sig[i] = -1
        return sig

    def s_pullback_ema20_trend(o, h, l, c, ind):
        e20 = ind["ema20"]
        e50 = ind["ema50"]
        n = len(c)
        sig = np.zeros(n, dtype=int)
        for i in range(55, n - 2):
            if np.isnan(e50[i]) or np.isnan(e20[i]):
                continue
            if e20[i] > e50[i] and l[i] <= e20[i] and c[i] > e20[i] and c[i] > o[i]:
                sig[i] = 1
            elif e20[i] < e50[i] and h[i] >= e20[i] and c[i] < e20[i] and c[i] < o[i]:
                sig[i] = -1
        return sig

    return {
        "1. BB(20, 2.5) + RSI(14) 25/75 [Actual]": s_bb25_rsi14,
        "2. BB(20, 2.0) + RSI(14) 30/70 [Rebote]": s_bb20_rsi14,
        "3. BB(20, 2.5) + RSI(7) 18/82 [Rebote Rápido]": s_bb25_rsi7,
        "4. Donchian(30) + Mecha Rechazo [Piso/Techo]": s_donchian30_rechazo,
        "5. 3 Velas Fuertes + RSI [Agotamiento]": s_3velas_agotamiento,
        "6. Ruptura Donchian(15) + EMA(20) [Impulso]": s_ruptura_donchian15_ema20,
        "7. Ruptura Donchian(20) + EMA(50) [Impulso]": s_ruptura_donchian20_ema50,
        "8. Bollinger Squeeze + Ruptura [Explosión]": s_bb_squeeze_explosion,
        "9. Vela Marubozu (>1.8 ATR) [Continuación]": s_marubozu_continuacion,
        "10. Pullback EMA(20) en Tendencia [Trend]": s_pullback_ema20_trend,
    }


def simulate_signals(
    epochs: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    barrier_pct: float,
    net_payout: float,
) -> Tuple[int, int, Dict[int, List[int]]]:
    wins = 0
    losses = 0
    by_hour: Dict[int, List[int]] = defaultdict(lambda: [0, 0])  # [wins, losses]
    n = len(closes)
    cooldown_until = 0

    for i in range(n - 2):
        s = signals[i]
        if s == 0 or i < cooldown_until:
            continue
        entry = closes[i]
        if s == 1:
            target = entry * (1.0 + barrier_pct)
            won = (highs[i + 1] >= target) or (highs[i + 2] >= target)
        else:
            target = entry * (1.0 - barrier_pct)
            won = (lows[i + 1] <= target) or (lows[i + 2] <= target)

        hr = datetime.fromtimestamp(int(epochs[i]), tz=CCS_TZ).hour
        if won:
            wins += 1
            by_hour[hr][0] += 1
        else:
            losses += 1
            by_hour[hr][1] += 1
        cooldown_until = i + 3  # No solapar operaciones (2m + 1m enfriamiento)

    return wins, losses, by_hour


def push_tab(tab_name: str, headers: List[str], rows: List[List]) -> None:
    if not APPS_SCRIPT_URL:
        logger.warning("APPS_SCRIPT_URL no configurado; omitiendo envío de %s", tab_name)
        return
    resp = requests.post(
        APPS_SCRIPT_URL,
        json={
            "secret": APPS_SCRIPT_SECRET,
            "tab_name": tab_name,
            "headers": headers,
            "rows": rows,
            "clear": True,
        },
        timeout=30,
    )
    resp.raise_for_status()
    logger.info("Pestaña '%s' actualizada en Google Sheet: %s", tab_name, resp.json())


async def run_lab() -> None:
    logger.info(
        "Iniciando Laboratorio Deriv Touch | Días: %d | Pago objetivo: %.2f:1",
        DAYS_HISTORY,
        TARGET_PAYOUT,
    )
    strategies = build_strategies()
    req_counter = [0]

    # Acumuladores globales
    strat_totals = {name: [0, 0, 0.0] for name in strategies}  # [wins, losses, pnl_10]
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
                "%s | Velas: %d | Barrera calibrada: %.4f%% (pago real %.2fx)",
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

            ind = {
                "bb25": bollinger(closes, 20, 2.5),
                "bb20": bollinger(closes, 20, 2.0),
                "rsi14": rsi_series(closes, 14),
                "rsi7": rsi_series(closes, 7),
                "atr14": atr_series(highs, lows, closes, 14),
                "ema20": ema(closes, 20),
                "ema50": ema(closes, 50),
            }

            for name, fn in strategies.items():
                sigs = fn(opens, highs, lows, closes, ind)
                w, l, by_hr = simulate_signals(epochs, highs, lows, closes, sigs, barrier_pct, actual_ratio)
                tot = w + l
                pnl_10 = round(w * (10.0 * actual_ratio) - l * 10.0, 2)
                strat_totals[name][0] += w
                strat_totals[name][1] += l
                strat_totals[name][2] += pnl_10

                for hr, (hw, hl) in by_hr.items():
                    strat_hours[name][hr][0] += hw
                    strat_hours[name][hr][1] += hl

                if tot >= 15:
                    wr = (w / tot) * 100.0
                    ev = (w * actual_ratio - l) / tot
                    strat_market_rows.append([
                        name, sym, tot, w, l, round(wr, 2), round(ev, 4), pnl_10
                    ])

    # 1. Ranking de Estrategias
    breakeven_wr = round((1.0 / (1.0 + TARGET_PAYOUT)) * 100.0, 2)
    ranking_rows = []
    for name, (w, l, pnl_10) in strat_totals.items():
        tot = w + l
        wr = round((w / tot) * 100.0, 2) if tot > 0 else 0.0
        ev = round(pnl_10 / (tot * 10.0), 4) if tot > 0 else 0.0
        verdict = "RENTABLE" if ev > 0.03 else ("NEUTRAL" if ev >= -0.03 else "NEGATIVA")
        ranking_rows.append([
            name, f"{TARGET_PAYOUT:.2f}:1", tot, w, l, wr, breakeven_wr, ev, round(pnl_10, 2), verdict
        ])
    ranking_rows.sort(key=lambda r: r[7], reverse=True)

    logger.info("=== RANKING DE ESTRATEGIAS (%d días, pago %.2f:1) ===", DAYS_HISTORY, TARGET_PAYOUT)
    for r in ranking_rows:
        logger.info("%s | Trades: %d | WR: %.2f%% (eq %.2f%%) | EV: %+.4f | P&L($10): %+.2f | %s",
                    r[0], r[2], r[5], r[6], r[7], r[8], r[9])

    push_tab(
        "Ranking Estrategias",
        [
            "Estrategia", "Pago Objetivo", "Total Trades", "Ganadas", "Perdidas",
            "% Acierto", "Equilibrio (%)", "Expectativa ($/$1)", "P&L ($10 fijo)", "Veredicto",
        ],
        ranking_rows,
    )

    # 2. Top combinaciones Estrategia x Mercado (top 40 por Expectativa)
    strat_market_rows.sort(key=lambda r: r[6], reverse=True)
    push_tab(
        "Mejor por Mercado",
        ["Estrategia", "Mercado", "Trades", "Ganadas", "Perdidas", "% Acierto", "Expectativa ($/$1)", "P&L ($10 fijo)"],
        strat_market_rows[:40],
    )

    # 3. Desglose por Hora (Caracas) de la estrategia #1
    best_strat = ranking_rows[0][0]
    hour_rows = []
    for hr in range(24):
        hw, hl = strat_hours[best_strat][hr]
        tot = hw + hl
        wr = round((hw / tot) * 100.0, 2) if tot > 0 else 0.0
        ev = round((hw * TARGET_PAYOUT - hl) / tot, 4) if tot > 0 else 0.0
        hour_rows.append([f"{hr:02d}:00 - {hr:02d}:59 CCS", best_strat, tot, hw, hl, wr, ev])
    push_tab(
        "Mejor por Hora (CCS)",
        ["Hora (Caracas)", "Estrategia #1", "Trades", "Ganadas", "Perdidas", "% Acierto", "Expectativa ($/$1)"],
        hour_rows,
    )

    # 4. Calibración usada
    push_tab(
        "Calibración Deriv",
        ["Mercado", "Velas Analizadas", "Barrera Real (%)", "Pago Neto Real (x)"],
        calibration_rows,
    )


if __name__ == "__main__":
    asyncio.run(run_lab())
