import asyncio
import json
import logging
import os
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import requests
import websockets

from lab import (
    DERIV_WS_URL,
    SYMBOLS,
    atr_series,
    bollinger,
    ema,
    fetch_historical_candles,
    push_tab,
    rsi_series,
    ws_request,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_multilab")

DAYS_HISTORY = int(os.getenv("DAYS_HISTORY", "30"))


async def calibrate_simple_call(
    ws, symbol: str, duration_min: int, req_counter: List[int]
) -> Optional[float]:
    """Consulta el pago neto real de Rise/Fall (CALL sin barrera)."""
    req_counter[0] += 1
    resp = await ws_request(
        ws,
        {
            "proposal": 1,
            "amount": 10,
            "basis": "stake",
            "contract_type": "CALL",
            "currency": "USD",
            "duration": duration_min,
            "duration_unit": "m",
            "underlying_symbol": symbol,
        },
        req_counter[0],
    )
    if "error" in resp:
        return None
    prop = resp["proposal"]
    ask = float(prop["ask_price"])
    payout = float(prop["payout"])
    return (payout - ask) / ask if ask > 0 else None


async def calibrate_barrier_contract(
    ws,
    symbol: str,
    contract_type: str,
    sign: str,
    target_payout: float,
    inverse_monotone: bool,
    req_counter: List[int],
    pip_size: int,
    spot: float,
    recent_range: float,
) -> Optional[Tuple[float, float]]:
    """
    Calibra la barrera real de Deriv en vivo para ONETOUCH, NOTOUCH o Higher/Lower (CALL con barrera).
    inverse_monotone=True cuando a MAYOR distancia el pago BAJA (ej. NOTOUCH o CALL con barrera negativa).
    """
    min_step = 10 ** (-pip_size)
    if contract_type == "CALL":
        base = max(recent_range * 0.10, spot * 0.0002, min_step * 3)
        low_off = max(base * 0.10, min_step)
        high_off = base * 1.8
    else:
        base = max(recent_range * 0.25, spot * 0.0005, min_step * 5)
        low_off = max(base * 0.08, min_step)
        high_off = base * 4.0

    best_pct = None
    best_ratio = None
    best_diff = float("inf")
    consecutive_errors = 0

    for _ in range(8):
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
                "contract_type": contract_type,
                "currency": "USD",
                "duration": 2,
                "duration_unit": "m",
                "underlying_symbol": symbol,
                "barrier": f"{sign}{mid:.{pip_size}f}",
            },
            req_counter[0],
        )
        if "error" in resp:
            consecutive_errors += 1
            err_raw = resp["error"].get("message", str(resp["error"]))
            err = err_raw.lower()
            logger.warning("Calibración %s %s (%s%.*f): %s", symbol, contract_type, sign, pip_size, mid, err_raw)
            if consecutive_errors >= 3:
                # Enviar ping para reiniciar contador de errores consecutivos en Deriv
                req_counter[0] += 1
                await ws_request(ws, {"ping": 1}, req_counter[0])
                break
            if any(k in err for k in ("too close", "greater", "minimum", "at least")):
                low_off = mid * 1.3
                if low_off >= high_off:
                    high_off = low_off * 2.5
            elif any(k in err for k in ("too far", "less", "maximum", "exceed")):
                high_off = mid * 0.5
            else:
                req_counter[0] += 1
                await ws_request(ws, {"ping": 1}, req_counter[0])
                break
            continue

        consecutive_errors = 0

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

        if not inverse_monotone:
            # Mayor distancia -> mayor pago (ONETOUCH +off, Higher/Lower CALL +off)
            if net_ratio < target_payout:
                low_off = mid
                if high_off - low_off < min_step * 2:
                    high_off = mid * 1.8
            else:
                high_off = mid
        else:
            # Mayor distancia -> menor pago (NOTOUCH +off, Higher/Lower CALL -off)
            if net_ratio > target_payout:
                low_off = mid
                if high_off - low_off < min_step * 2:
                    high_off = mid * 1.8
            else:
                high_off = mid

    if best_pct is None:
        return None
    return best_pct, best_ratio


def build_core_strategies() -> Dict[str, Callable]:
    def s_marubozu(o, h, l, c, ind):
        atr, e20 = ind["atr14"], ind["ema20"]
        sig = np.zeros(len(c), dtype=int)
        for i in range(25, len(c) - 6):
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

    def s_bb_squeeze(o, h, l, c, ind):
        up, mid, lo = ind["bb20"]
        width = (up - lo) / np.where(mid > 0, mid, np.nan)
        sig = np.zeros(len(c), dtype=int)
        for i in range(45, len(c) - 6):
            if np.isnan(width[i]):
                continue
            min_w = np.nanmin(width[i - 20:i])
            if width[i - 1] <= min_w * 1.05:
                if c[i] > up[i]:
                    sig[i] = 1
                elif c[i] < lo[i]:
                    sig[i] = -1
        return sig

    def s_donchian15_ema20(o, h, l, c, ind):
        e20 = ind["ema20"]
        sig = np.zeros(len(c), dtype=int)
        for i in range(25, len(c) - 6):
            if np.isnan(e20[i]):
                continue
            if c[i] > np.max(h[i - 15:i]) and c[i] > e20[i]:
                sig[i] = 1
            elif c[i] < np.min(l[i - 15:i]) and c[i] < e20[i]:
                sig[i] = -1
        return sig

    def s_bb25_rsi14(o, h, l, c, ind):
        up, _, lo = ind["bb25"]
        r = ind["rsi14"]
        sig = np.zeros(len(c), dtype=int)
        sig[(c <= lo) & (r <= 25)] = 1
        sig[(c >= up) & (r >= 75)] = -1
        return sig

    def s_pullback_ema20(o, h, l, c, ind):
        e20, e50 = ind["ema20"], ind["ema50"]
        sig = np.zeros(len(c), dtype=int)
        for i in range(55, len(c) - 6):
            if np.isnan(e50[i]) or np.isnan(e20[i]):
                continue
            if e20[i] > e50[i] and l[i] <= e20[i] and c[i] > e20[i] and c[i] > o[i]:
                sig[i] = 1
            elif e20[i] < e50[i] and h[i] >= e20[i] and c[i] < e20[i] and c[i] < o[i]:
                sig[i] = -1
        return sig

    return {
        "Marubozu (>1.8 ATR) [Impulso]": s_marubozu,
        "Bollinger Squeeze [Explosión]": s_bb_squeeze,
        "Ruptura Donchian(15)+EMA20": s_donchian15_ema20,
        "BB(20,2.5)+RSI(14) [Rebote]": s_bb25_rsi14,
        "Pullback EMA20 [Tendencia]": s_pullback_ema20,
    }


def eval_contract(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    kind: str,
    duration_min: int,
    barrier_pct: float,
) -> Tuple[int, int]:
    wins = 0
    losses = 0
    n = len(closes)
    cooldown_until = 0

    for i in range(n - duration_min - 1):
        s = signals[i]
        if s == 0 or i < cooldown_until:
            continue
        entry = closes[i]

        if kind == "ONETOUCH":
            if s == 1:
                target = entry * (1.0 + barrier_pct)
                won = np.max(highs[i + 1: i + 1 + duration_min]) >= target
            else:
                target = entry * (1.0 - barrier_pct)
                won = np.min(lows[i + 1: i + 1 + duration_min]) <= target

        elif kind == "NOTOUCH":
            # Si señal es UP, ponemos barrera NOTOUCH abajo (-barrier); si DOWN, arriba (+barrier)
            if s == 1:
                target = entry * (1.0 - barrier_pct)
                won = np.min(lows[i + 1: i + 1 + duration_min]) > target
            else:
                target = entry * (1.0 + barrier_pct)
                won = np.max(highs[i + 1: i + 1 + duration_min]) < target

        elif kind == "RISE_FALL":
            exit_p = closes[i + duration_min]
            won = (exit_p > entry) if s == 1 else (exit_p < entry)

        elif kind == "HL_SNIPER":
            # Barrera en contra (debe cerrar más allá de la barrera)
            exit_p = closes[i + duration_min]
            if s == 1:
                won = exit_p > entry * (1.0 + barrier_pct)
            else:
                won = exit_p < entry * (1.0 - barrier_pct)

        elif kind == "HL_PRECISION":
            # Barrera a favor (colchón a favor al cierre)
            exit_p = closes[i + duration_min]
            if s == 1:
                won = exit_p > entry * (1.0 - barrier_pct)
            else:
                won = exit_p < entry * (1.0 + barrier_pct)
        else:
            continue

        if won:
            wins += 1
        else:
            losses += 1
        cooldown_until = i + duration_min + 1

    return wins, losses


async def run_multicontract_lab() -> None:
    logger.info("Iniciando Laboratorio MULTI-CONTRATOS Deriv | Días: %d", DAYS_HISTORY)
    strategies = build_core_strategies()
    req_counter = [0]

    # (contract_label, strategy_name) -> [wins, losses, pnl_10, ratio_sum, ratio_count]
    acc = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym in SYMBOLS:
            # 1. Calibrar todos los contratos en vivo para este índice
            req_counter[0] += 1
            sample = await ws_request(
                ws,
                {
                    "ticks_history": sym,
                    "adjust_start_time": 1,
                    "count": 30,
                    "end": "latest",
                    "granularity": 60,
                    "style": "candles",
                },
                req_counter[0],
            )
            sc = sample.get("candles", [])
            if not sc:
                continue
            pip_size = int(sample.get("pip_size", 2))
            spot = float(sc[-1]["close"])
            recent_range = max(float(c["high"]) for c in sc) - min(float(c["low"]) for c in sc)

            contracts_spec = []

            # Rise/Fall 1m, 2m, 5m
            for dur in (1, 2, 5):
                r = await calibrate_simple_call(ws, sym, dur, req_counter)
                if r:
                    contracts_spec.append((f"Rise/Fall ({dur}m)", "RISE_FALL", dur, 0.0, r))

            # Touch 2m ~1.60x
            cal = await calibrate_barrier_contract(ws, sym, "ONETOUCH", "+", 1.60, False, req_counter, pip_size, spot, recent_range)
            if cal:
                contracts_spec.append(("Touch 2m (~1.60x)", "ONETOUCH", 2, cal[0], cal[1]))

            # No Touch 2m ~0.60x
            cal = await calibrate_barrier_contract(ws, sym, "NOTOUCH", "+", 0.60, True, req_counter, pip_size, spot, recent_range)
            if cal:
                contracts_spec.append(("No Touch 2m (~0.60x)", "NOTOUCH", 2, cal[0], cal[1]))

            # Higher/Lower Sniper 2m ~1.60x
            cal = await calibrate_barrier_contract(ws, sym, "CALL", "+", 1.60, False, req_counter, pip_size, spot, recent_range)
            if cal:
                contracts_spec.append(("Higher/Lower Sniper 2m (~1.60x)", "HL_SNIPER", 2, cal[0], cal[1]))

            # Higher/Lower Precisión 2m ~0.45x
            cal = await calibrate_barrier_contract(ws, sym, "CALL", "-", 0.45, True, req_counter, pip_size, spot, recent_range)
            if cal:
                contracts_spec.append(("Higher/Lower Precisión 2m (~0.45x)", "HL_PRECISION", 2, cal[0], cal[1]))

            # 2. Descargar velas históricas
            candles = await fetch_historical_candles(ws, sym, DAYS_HISTORY, req_counter)
            logger.info("%s | Velas: %d | Contratos calibrados: %d", sym, len(candles), len(contracts_spec))

            opens = np.array([float(c["open"]) for c in candles], dtype=float)
            highs = np.array([float(c["high"]) for c in candles], dtype=float)
            lows = np.array([float(c["low"]) for c in candles], dtype=float)
            closes = np.array([float(c["close"]) for c in candles], dtype=float)

            ind = {
                "bb25": bollinger(closes, 20, 2.5),
                "bb20": bollinger(closes, 20, 2.0),
                "rsi14": rsi_series(closes, 14),
                "atr14": atr_series(highs, lows, closes, 14),
                "ema20": ema(closes, 20),
                "ema50": ema(closes, 50),
            }

            # 3. Evaluar cada estrategia en cada contrato
            for sname, fn in strategies.items():
                sigs = fn(opens, highs, lows, closes, ind)
                for clabel, kind, dur, bpct, ratio in contracts_spec:
                    w, l = eval_contract(highs, lows, closes, sigs, kind, dur, bpct)
                    pnl_10 = w * (10.0 * ratio) - l * 10.0
                    key = (clabel, sname)
                    acc[key][0] += w
                    acc[key][1] += l
                    acc[key][2] += pnl_10
                    acc[key][3] += ratio
                    acc[key][4] += 1

    # --- Tabla 1: Ranking completo Multi-Contrato ---
    detail_rows = []
    by_contract = defaultdict(list)

    for (clabel, sname), (w, l, pnl_10, r_sum, r_cnt) in acc.items():
        tot = w + l
        if tot == 0:
            continue
        avg_ratio = r_sum / max(r_cnt, 1)
        wr = (w / tot) * 100.0
        eq_wr = (1.0 / (1.0 + avg_ratio)) * 100.0
        ev = pnl_10 / (tot * 10.0)
        verdict = "RENTABLE" if ev > 0.01 else ("CERCA_BE" if ev >= -0.025 else "NEGATIVA")
        row = [
            clabel, sname, round(avg_ratio, 2), tot, w, l,
            round(wr, 2), round(eq_wr, 2), round(ev, 4), round(pnl_10, 2), verdict,
        ]
        detail_rows.append(row)
        by_contract[clabel].append(row)

    detail_rows.sort(key=lambda r: r[8], reverse=True)

    # --- Tabla 2: Resumen comparativo por Tipo de Contrato ---
    summary_rows = []
    for clabel, rows in by_contract.items():
        rows.sort(key=lambda r: r[8], reverse=True)
        best = rows[0]
        avg_ev = float(np.mean([r[8] for r in rows]))
        avg_wr = float(np.mean([r[6] for r in rows]))
        eq_wr = best[7]
        avg_ratio = best[2]
        # Margen/ventaja promedio de la casa en %
        house_edge_pct = round(-avg_ev * 100.0, 2)
        summary_rows.append([
            clabel, avg_ratio, round(avg_wr, 2), eq_wr,
            round(avg_ev, 4), house_edge_pct, best[1], best[8],
        ])
    summary_rows.sort(key=lambda r: r[4], reverse=True)

    logger.info("=== RESUMEN POR TIPO DE CONTRATO (%d días) ===", DAYS_HISTORY)
    for r in summary_rows:
        logger.info("%s | Pago: %.2fx | WR: %.2f%% (eq %.2f%%) | EV prom: %+.4f | Spread Deriv: %.2f%% | Mejor: %s (%+.4f)",
                    r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7])

    push_tab(
        "Resumen por Contrato",
        [
            "Tipo de Contrato", "Pago Real (x)", "% Acierto Prom.", "Equilibrio (%)",
            "EV Promedio ($/$1)", "Comisión/Spread Deriv (%)", "Mejor Estrategia", "Mejor EV ($/$1)",
        ],
        summary_rows,
    )

    push_tab(
        "Ranking Multi-Contrato",
        [
            "Tipo de Contrato", "Estrategia", "Pago Real (x)", "Trades", "Ganadas", "Perdidas",
            "% Acierto", "Equilibrio (%)", "Expectativa ($/$1)", "P&L ($10 fijo)", "Veredicto",
        ],
        detail_rows,
    )


if __name__ == "__main__":
    asyncio.run(run_multicontract_lab())
