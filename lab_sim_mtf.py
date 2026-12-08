import asyncio
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import websockets

from lab_contexto import (
    DERIV_WS_URL,
    SYMBOLS,
    DAYS_HISTORY,
    CCS_TZ,
    atr_series,
    adx_series,
    ema,
    macd_series,
    rolling_max_prev,
    rolling_min_prev,
    build_htf_trend_5m,
    s5_bos_mtf_adx,
    s7_mtf_macd_adx,
    calibrate_live_barrier_pct,
    fetch_historical_candles,
    push_tab,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_sim_mtf")

RIESGO_DIARIO = 50.0
META_DIARIA = 50.0


def session_date_ccs(epoch: int) -> str:
    """Fecha de sesión (7:00 AM -> 6:00 AM Caracas, igual que main.py)."""
    dt = datetime.fromtimestamp(epoch, tz=CCS_TZ) - timedelta(hours=6)
    return dt.strftime("%Y-%m-%d")


def compute_be_ladder(steps: int, risk: float, ratio: float) -> List[float]:
    """Escalera Break-Even exacta de N pasos para el ratio de pago dado."""
    weights = [1.0]
    cum = 1.0
    for _ in range(1, steps):
        w = cum / ratio
        weights.append(w)
        cum += w
    tot = sum(weights)
    return [risk * (w / tot) for w in weights]


def trailing_floor_actual(peak: float, meta: float = META_DIARIA) -> Optional[float]:
    if peak < meta * 0.60:  # < $30
        return None
    if peak < meta * 0.80:  # $30..$39.99 -> $0 BE
        return 0.0
    if peak < meta * 1.00:  # $40..$49.99 -> +$25
        return meta * 0.50
    extra = int((peak - meta) // (meta * 0.50))
    return meta * (0.75 + extra * 0.40)


def trailing_floor_protector(peak: float, meta: float = META_DIARIA) -> Optional[float]:
    if peak < meta * 0.50:  # < $25
        return None
    if peak < meta * 0.80:  # $25..$39.99 -> +$10
        return meta * 0.20
    if peak < meta * 1.00:  # $40..$49.99 -> +$25
        return meta * 0.50
    extra = int((peak - meta) // (meta * 0.50))
    return meta * (0.75 + extra * 0.40)


def build_global_trade_stream(
    raw_events: List[Tuple[int, str, bool, float]]
) -> List[Tuple[int, str, bool, float]]:
    """
    Une las señales de los 10 mercados cronológicamente y aplica el candado real del bot:
    estrictamente 1 operación abierta a la vez (2 minutos = 120s de bloqueo).
    """
    raw_events.sort(key=lambda x: x[0])
    filtered = []
    busy_until = -1
    for ep, sym, won, ratio in raw_events:
        if ep < busy_until:
            continue
        filtered.append((ep, sym, won, ratio))
        busy_until = ep + 120
    return filtered


def simulate_30_daily_sessions(
    stream: List[Tuple[int, str, bool, float]],
    plan: str,
    steps: int,
    trailing_mode: str,
) -> Tuple[dict, List[list]]:
    """
    Simula día por día (sesión 7AM->6AM CCS) exactamente como opera el bot en vivo.
    """
    by_day: Dict[str, List[Tuple[int, str, bool, float]]] = defaultdict(list)
    for ev in stream:
        by_day[session_date_ccs(ev[0])].append(ev)

    days = sorted(by_day.keys())
    if not days:
        return {}, []

    avg_r = float(np.mean([e[3] for e in stream]))
    ladder = compute_be_ladder(steps, RIESGO_DIARIO, avg_r)

    daily_rows: List[list] = []
    daily_pnls: List[float] = []
    total_trades_taken = 0

    for day in days:
        trades = by_day[day]
        pnl = 0.0
        peak = 0.0
        step = 0
        t_count = 0
        wins_d = 0
        reason = "CORTE 6AM"

        for _, _, won, r in trades:
            floor = None
            if trailing_mode == "actual":
                floor = trailing_floor_actual(peak, META_DIARIA)
            elif trailing_mode == "protector":
                floor = trailing_floor_protector(peak, META_DIARIA)

            # Verificar si ya tocó el piso del trailing antes de abrir
            if floor is not None and pnl <= floor + 0.50:
                reason = "BREAK-EVEN ($0)" if abs(pnl) <= 1.5 else f"TRAILING (+${pnl:.0f})"
                break

            # Calcular stake
            if plan == "fixed":
                stake = 10.0
                if RIESGO_DIARIO + pnl < stake:
                    stake = max(1.0, RIESGO_DIARIO + pnl)
            else:
                stake = ladder[min(step, len(ladder) - 1)]
                # No arriesgar por debajo del stop -$50 ni por debajo del piso trailing activo
                max_risk_allowed = (pnl - floor) if floor is not None else (RIESGO_DIARIO + pnl)
                if max_risk_allowed < 1.0:
                    reason = "BREAK-EVEN ($0)" if abs(pnl) <= 1.5 else f"TRAILING (+${pnl:.0f})"
                    break
                if stake > max_risk_allowed:
                    stake = max_risk_allowed

            # Ejecutar trade
            t_count += 1
            total_trades_taken += 1
            if won:
                pnl += stake * r
                wins_d += 1
                step = 0
            else:
                pnl -= stake
                step += 1

            if pnl > peak:
                peak = pnl

            # Revisar cierre inmediato tras resultado
            if pnl <= -RIESGO_DIARIO + 0.05:
                pnl = -RIESGO_DIARIO
                reason = "STOP -$50"
                break

            if plan == "fixed":
                if pnl >= META_DIARIA:
                    reason = f"META (+${pnl:.0f})"
                    break
            else:
                new_floor = (
                    trailing_floor_actual(peak, META_DIARIA)
                    if trailing_mode == "actual"
                    else trailing_floor_protector(peak, META_DIARIA)
                )
                if new_floor is not None and pnl <= new_floor + 0.50:
                    reason = "BREAK-EVEN ($0)" if abs(pnl) <= 1.5 else f"TRAILING (+${pnl:.0f})"
                    break
                if step >= steps and pnl <= -RIESGO_DIARIO + 0.50:
                    pnl = -RIESGO_DIARIO
                    reason = "STOP -$50"
                    break

        daily_pnls.append(round(pnl, 2))
        daily_rows.append([
            day, t_count, wins_d, t_count - wins_d, round(peak, 2), round(pnl, 2), reason
        ])

    n_days = len(daily_pnls)
    win_days = sum(1 for x in daily_pnls if x > 1.5)
    be_days = sum(1 for x in daily_pnls if -1.5 <= x <= 1.5)
    loss_days = sum(1 for x in daily_pnls if x < -1.5)

    eq = 0.0
    max_eq = 0.0
    max_dd = 0.0
    for x in daily_pnls:
        eq += x
        if eq > max_eq:
            max_eq = eq
        dd = max_eq - eq
        if dd > max_dd:
            max_dd = dd

    summary = {
        "days": n_days,
        "trades": total_trades_taken,
        "win_days": win_days,
        "be_days": be_days,
        "loss_days": loss_days,
        "pnl": round(sum(daily_pnls), 2),
        "max_dd": round(max_dd, 2),
        "best_day": round(max(daily_pnls), 2),
        "worst_day": round(min(daily_pnls), 2),
        "ladder_str": " -> ".join(f"${s:.2f}" for s in ladder) if plan != "fixed" else "$10.00 fijo",
    }
    return summary, daily_rows


async def run_sim_mtf():
    logger.info("Iniciando Simulación 30 Días Reales (1 trade a la vez, 7AM->6AM CCS) | MTF 2:1 vs MTF 1.60:1 vs BOS 2:1")
    req_counter = [0]

    events_mtf_20 = []
    events_mtf_16 = []
    events_bos_20 = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym in SYMBOLS:
            cal_20 = await calibrate_live_barrier_pct(ws, sym, 2.00, req_counter)
            await asyncio.sleep(0.35)
            cal_16 = await calibrate_live_barrier_pct(ws, sym, 1.60, req_counter)
            await asyncio.sleep(0.35)
            if not cal_20 or not cal_16:
                logger.warning("Sin calibración completa para %s; saltando", sym)
                continue

            bp20, r20 = cal_20
            bp16, r16 = cal_16
            candles = await fetch_historical_candles(ws, sym, DAYS_HISTORY, req_counter)
            logger.info("%s | %d velas | 2:1=%.4f%% (%.2fx) | 1.60=%.4f%% (%.2fx)",
                        sym, len(candles), bp20 * 100, r20, bp16 * 100, r16)

            epochs = np.array([int(c["epoch"]) for c in candles], dtype=np.int64)
            o = np.array([float(c["open"]) for c in candles], dtype=float)
            h = np.array([float(c["high"]) for c in candles], dtype=float)
            l = np.array([float(c["low"]) for c in candles], dtype=float)
            c = np.array([float(c["close"]) for c in candles], dtype=float)

            m_line, m_sig, m_hist = macd_series(c)
            ind = {
                "atr14": atr_series(h, l, c, 14),
                "adx14": adx_series(h, l, c, 14),
                "ema20": ema(c, 20),
                "macd_line": m_line,
                "macd_sig": m_sig,
                "macd_hist": m_hist,
                "hh15": rolling_max_prev(h, 15),
                "ll15": rolling_min_prev(l, 15),
                "trend5m": build_htf_trend_5m(epochs, c),
            }

            mtf_sigs = s7_mtf_macd_adx(o, h, l, c, ind)
            bos_sigs = s5_bos_mtf_adx(o, h, l, c, ind)

            for idx, d in mtf_sigs:
                if idx + 2 >= len(c):
                    continue
                entry = c[idx]
                ep = int(epochs[idx])
                w20 = (h[idx + 1] >= entry * (1 + bp20) or h[idx + 2] >= entry * (1 + bp20)) if d == "UP" else (l[idx + 1] <= entry * (1 - bp20) or l[idx + 2] <= entry * (1 - bp20))
                w16 = (h[idx + 1] >= entry * (1 + bp16) or h[idx + 2] >= entry * (1 + bp16)) if d == "UP" else (l[idx + 1] <= entry * (1 - bp16) or l[idx + 2] <= entry * (1 - bp16))
                events_mtf_20.append((ep, sym, bool(w20), r20))
                events_mtf_16.append((ep, sym, bool(w16), r16))

            for idx, d in bos_sigs:
                if idx + 2 >= len(c):
                    continue
                entry = c[idx]
                ep = int(epochs[idx])
                w20 = (h[idx + 1] >= entry * (1 + bp20) or h[idx + 2] >= entry * (1 + bp20)) if d == "UP" else (l[idx + 1] <= entry * (1 - bp20) or l[idx + 2] <= entry * (1 - bp20))
                events_bos_20.append((ep, sym, bool(w20), r20))

    stream_mtf_20 = build_global_trade_stream(events_mtf_20)
    stream_mtf_16 = build_global_trade_stream(events_mtf_16)
    stream_bos_20 = build_global_trade_stream(events_bos_20)

    configs = [
        ("MTF (5m+1m) [2:1]", stream_mtf_20, "1. Escalera 5 Pasos BE + Trailing Actual", "ladder", 5, "actual"),
        ("MTF (5m+1m) [2:1]", stream_mtf_20, "2. Escalera 5 Pasos BE + Trailing Protector (+$25->+$10)", "ladder", 5, "protector"),
        ("MTF (5m+1m) [2:1]", stream_mtf_20, "3. Escalera 4 Pasos BE + Trailing Actual", "ladder", 4, "actual"),
        ("MTF (5m+1m) [2:1]", stream_mtf_20, "4. Escalera 4 Pasos BE + Trailing Protector (+$25->+$10)", "ladder", 4, "protector"),
        ("MTF (5m+1m) [2:1]", stream_mtf_20, "5. Stake Fijo ($10 | Stop -$50 | Meta +$50)", "fixed", 5, "none"),
        ("MTF (5m+1m) [1.60:1 Actual]", stream_mtf_16, "6. [Actual] Escalera 4 Pasos BE + Trailing Actual", "ladder", 4, "actual"),
        ("BOS + 5m + ADX [2:1]", stream_bos_20, "7. Escalera 5 Pasos BE + Trailing Actual", "ladder", 5, "actual"),
        ("BOS + 5m + ADX [2:1]", stream_bos_20, "8. Escalera 5 Pasos BE + Trailing Protector (+$25->+$10)", "ladder", 5, "protector"),
    ]

    summary_rows = []
    star_daily_rows = []

    for strat_label, stream, plan_label, p_type, steps, t_mode in configs:
        res, d_rows = simulate_30_daily_sessions(stream, p_type, steps, t_mode)
        if not res:
            continue
        if strat_label == "MTF (5m+1m) [2:1]" and steps == 5 and t_mode == "actual":
            star_daily_rows = d_rows
        summary_rows.append([
            strat_label,
            plan_label,
            res["days"],
            res["trades"],
            res["win_days"],
            res["be_days"],
            res["loss_days"],
            res["pnl"],
            res["max_dd"],
            res["best_day"],
            res["ladder_str"],
        ])
        logger.info("%s | %s | Días: %d (G:%d BE:%d P:%d) | P&L: %+.2f | DD: %.2f | Mejor: %+.2f",
                    strat_label, plan_label, res["days"], res["win_days"], res["be_days"],
                    res["loss_days"], res["pnl"], res["max_dd"], res["best_day"])

    summary_rows.sort(key=lambda r: r[7], reverse=True)

    push_tab(
        "Simulación 30 Días (MTF 2:1)",
        [
            "Estrategia", "Gestión de Riesgo", "Días", "Trades Totales",
            "Días Ganados", "Días BE ($0)", "Días Perdidos (-$50)",
            "P&L 30 Días ($)", "Drawdown Máx ($)", "Mejor Día ($)", "Escalera ($50)",
        ],
        summary_rows,
    )

    push_tab(
        "Detalle Diario (MTF 2:1 5P)",
        ["Fecha Sesión (CCS)", "Trades", "Ganadas", "Perdidas", "Pico Máx ($)", "P&L Día ($)", "Motivo Cierre"],
        star_daily_rows,
    )


if __name__ == "__main__":
    asyncio.run(run_sim_mtf())
