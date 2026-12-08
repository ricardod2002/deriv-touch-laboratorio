import asyncio
import logging
import os
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import websockets

from lab_contexto import (
    DERIV_WS_URL,
    SYMBOLS,
    DAYS_HISTORY,
    atr_series,
    adx_series,
    ema,
    macd_series,
    rolling_max_prev,
    rolling_min_prev,
    build_htf_trend_5m,
    s7_mtf_macd_adx,
    calibrate_live_barrier_pct,
    fetch_historical_candles,
    push_tab,
)
from lab_sim_mtf import (
    RIESGO_DIARIO,
    META_DIARIA,
    session_date_ccs,
    compute_be_ladder,
    build_global_trade_stream,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_trailing_mc")

MC_MONTHS = 1000
DAYS_PER_MONTH = 30
MC_SEED = 42


# ---------------------------------------------------------------------------
# 9 configuraciones de Trailing Stop / Salida diaria (sobre MTF 1.60:1 4P BE)
# Cada función devuelve: (floor_pnl_or_None, hard_tp_or_None)
# ---------------------------------------------------------------------------
def floor_actual(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """1. Actual del bot: +$30->BE, +$40->+$25, +$50->+$37.50, +40% c/+$25."""
    if peak < 30.0:
        return None, None
    if peak < 40.0:
        return 0.0, None
    if peak < 50.0:
        return 25.0, None
    extra = int((peak - 50.0) // 25.0)
    return 37.5 + extra * 20.0, None


def floor_alineado_p1(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """2. Alineado a 2 wins de Paso 1 (+$37.18): +$35->+$18, +$50->+$35, +50% c/+$25."""
    if peak < 35.0:
        return None, None
    if peak < 50.0:
        return 18.0, None
    extra = int((peak - 50.0) // 25.0)
    return 35.0 + extra * 12.5, None


def floor_protector_temprano(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """3. Protector temprano: 1 win (+$18)->BE, 2 wins (+$35)->+$18, +$50->+$35, +60%."""
    if peak < 18.0:
        return None, None
    if peak < 35.0:
        return 0.0, None
    if peak < 50.0:
        return 18.0, None
    extra = int((peak - 50.0) // 25.0)
    return 35.0 + extra * 15.0, None


def floor_tp_50(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """4. Meta fija +$50 (Take Profit duro, sin trailing)."""
    return None, 50.0


def floor_tp_75(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """5. Meta fija +$75 (Take Profit duro 1.5:1, sin trailing)."""
    return None, 75.0


def floor_dinamico_20(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """6. Dinámico ajustado: activa en +$35, piso = Pico - $20."""
    if peak < 35.0:
        return None, None
    return peak - 20.0, None


def floor_dinamico_30(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """7. Dinámico medio: activa en +$35, piso = Pico - $30 (aguanta 2 pérdidas)."""
    if peak < 35.0:
        return None, None
    return peak - 30.0, None


def floor_dinamico_40(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """8. Dinámico holgado: activa en +$50, piso = Pico - $40 (aguanta 3 pérdidas)."""
    if peak < 50.0:
        return None, None
    return peak - 40.0, None


def floor_sin_trailing(peak: float) -> Tuple[Optional[float], Optional[float]]:
    """9. Sin Trailing: solo Stop -$50 y corte 6:00 AM."""
    return None, None


TRAILING_VARIANTS: List[Tuple[str, Callable[[float], Tuple[Optional[float], Optional[float]]]]] = [
    ("1. [Actual] +$30->BE | +$40->+$25 | +$50->+$37.50", floor_actual),
    ("2. Alineado Paso 1 (+$35->+$18 | +$50->+$35)", floor_alineado_p1),
    ("3. Protector Temprano (+$18->BE | +$35->+$18)", floor_protector_temprano),
    ("4. Meta Fija +$50 (TP duro, sin trailing)", floor_tp_50),
    ("5. Meta Fija +$75 (TP duro, sin trailing)", floor_tp_75),
    ("6. Dinámico Ajustado (Activa +$35, Pico -$20)", floor_dinamico_20),
    ("7. Dinámico Medio (Activa +$35, Pico -$30)", floor_dinamico_30),
    ("8. Dinámico Holgado (Activa +$50, Pico -$40)", floor_dinamico_40),
    ("9. Sin Trailing (Solo Stop -$50 y Corte 6AM)", floor_sin_trailing),
]


def simulate_one_day(
    outcomes: List[Tuple[bool, float]],
    ladder: List[float],
    floor_fn: Callable[[float], Tuple[Optional[float], Optional[float]]],
) -> Tuple[float, int, str]:
    """
    Simula una sesión diaria (7AM->6AM CCS) con Escalera 4P BE y la regla de trailing dada.
    Retorna (pnl_dia, trades_tomados, categoria: 'WIN' | 'BE' | 'LOSS').
    """
    pnl = 0.0
    peak = 0.0
    step = 0
    taken = 0
    max_steps = len(ladder)

    for won, ratio in outcomes:
        floor, hard_tp = floor_fn(peak)
        if hard_tp is not None and pnl >= hard_tp - 1e-6:
            break
        if floor is not None and pnl <= floor + 1e-6:
            break

        max_allowed = RIESGO_DIARIO + pnl
        if floor is not None:
            max_allowed = min(max_allowed, pnl - floor)
        if max_allowed < 0.50:
            break

        stake = min(ladder[step], max_allowed)
        taken += 1
        if won:
            pnl += stake * ratio
            step = 0
        else:
            pnl -= stake
            step += 1

        if pnl > peak:
            peak = pnl

        floor, hard_tp = floor_fn(peak)
        if hard_tp is not None and pnl >= hard_tp - 1e-6:
            break
        if pnl <= -RIESGO_DIARIO + 0.01 or step >= max_steps:
            break
        if floor is not None and pnl <= floor + 1e-6:
            break

    if pnl > 1.0:
        cat = "WIN"
    elif pnl < -1.0:
        cat = "LOSS"
    else:
        cat = "BE"
    return pnl, taken, cat


def eval_real_days(
    days_outcomes: List[List[Tuple[bool, float]]],
    ladder: List[float],
    floor_fn: Callable[[float], Tuple[Optional[float], Optional[float]]],
) -> dict:
    pnls = []
    wins = bes = losses = trades = 0
    for day_tr in days_outcomes:
        p, t, cat = simulate_one_day(day_tr, ladder, floor_fn)
        pnls.append(p)
        trades += t
        if cat == "WIN":
            wins += 1
        elif cat == "BE":
            bes += 1
        else:
            losses += 1

    eq = np.cumsum(pnls)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) else 0.0
    return {
        "real_pnl": round(float(np.sum(pnls)), 2),
        "real_dd": round(max_dd, 2),
        "real_wins": wins,
        "real_bes": bes,
        "real_losses": losses,
        "real_trades": trades,
        "real_best": round(float(np.max(pnls)), 2) if pnls else 0.0,
    }


def eval_monte_carlo(
    mc_days: List[List[Tuple[bool, float]]],
    ladder: List[float],
    floor_fn: Callable[[float], Tuple[Optional[float], Optional[float]]],
) -> dict:
    """
    Evalúa 1,000 meses simulados (30,000 sesiones diarias pareadas) con la misma secuencia
    de trades para todas las variantes -> comparación 100% justa sin ruido aleatorio.
    """
    n_days = len(mc_days)
    all_pnls = np.empty(n_days, dtype=np.float64)
    wins = bes = losses = 0
    total_trades = 0

    for i, day_tr in enumerate(mc_days):
        p, t, cat = simulate_one_day(day_tr, ladder, floor_fn)
        all_pnls[i] = p
        total_trades += t
        if cat == "WIN":
            wins += 1
        elif cat == "BE":
            bes += 1
        else:
            losses += 1

    # Agrupar en MC_MONTHS meses de DAYS_PER_MONTH días
    monthly_matrix = all_pnls.reshape(MC_MONTHS, DAYS_PER_MONTH)
    monthly_pnls = monthly_matrix.sum(axis=1)

    monthly_dds = np.empty(MC_MONTHS, dtype=np.float64)
    for m in range(MC_MONTHS):
        eq = np.cumsum(monthly_matrix[m])
        pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        monthly_dds[m] = float(np.max(pk - eq))

    avg_m_pnl = float(np.mean(monthly_pnls))
    med_m_pnl = float(np.median(monthly_pnls))
    pct_pos_months = float(np.mean(monthly_pnls > 0.0) * 100.0)
    avg_dd = float(np.mean(monthly_dds))
    p95_dd = float(np.percentile(monthly_dds, 95))
    calmar = avg_m_pnl / avg_dd if avg_dd > 0 else 0.0

    return {
        "mc_avg_pnl": round(avg_m_pnl, 2),
        "mc_med_pnl": round(med_m_pnl, 2),
        "mc_pct_pos_months": round(pct_pos_months, 1),
        "mc_pct_win_days": round(wins / n_days * 100.0, 1),
        "mc_pct_be_days": round(bes / n_days * 100.0, 1),
        "mc_pct_loss_days": round(losses / n_days * 100.0, 1),
        "mc_avg_dd": round(avg_dd, 2),
        "mc_p95_dd": round(p95_dd, 2),
        "mc_calmar": round(calmar, 2),
        "mc_trades_day": round(total_trades / n_days, 1),
    }


async def run_trailing_mc():
    logger.info(
        f"Iniciando Análisis Monte Carlo de Trailing Stop (MTF 1.60:1, {DAYS_HISTORY}d reales + {MC_MONTHS} meses MC)..."
    )
    req_counter = [0]
    raw_events: List[Tuple[int, str, bool, float]] = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym in SYMBOLS:
            cal_16 = await calibrate_live_barrier_pct(ws, sym, 1.60, req_counter)
            await asyncio.sleep(0.35)
            if not cal_16:
                logger.warning(f"  {sym}: sin calibración 1.60:1, omitido")
                continue

            bp16, r16 = cal_16
            candles = await fetch_historical_candles(ws, sym, DAYS_HISTORY, req_counter)
            if len(candles) < 500:
                logger.warning(f"  {sym}: pocas velas ({len(candles)}), omitido")
                continue

            logger.info("%s | %d velas | 1.60=%.4f%% (%.2fx)", sym, len(candles), bp16 * 100, r16)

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
            for idx, d in mtf_sigs:
                if idx + 2 >= len(c):
                    continue
                entry = c[idx]
                ep = int(epochs[idx])
                won = (
                    (h[idx + 1] >= entry * (1 + bp16) or h[idx + 2] >= entry * (1 + bp16))
                    if d == "UP"
                    else (l[idx + 1] <= entry * (1 - bp16) or l[idx + 2] <= entry * (1 - bp16))
                )
                raw_events.append((ep, sym, bool(won), r16))

    stream = build_global_trade_stream(raw_events)
    avg_r = float(np.mean([e[3] for e in stream]))
    win_rate = float(np.mean([1.0 if e[2] else 0.0 for e in stream]) * 100.0)
    ev_unit = (win_rate / 100.0) * avg_r - (1.0 - win_rate / 100.0)
    ladder = compute_be_ladder(4, RIESGO_DIARIO, avg_r)

    logger.info(
        f"Stream global MTF 1.60:1 (1 trade a la vez): {len(stream)} trades | "
        f"WR={win_rate:.2f}% | Pago={avg_r:.2f}:1 | EV={ev_unit:+.4f}"
    )

    # Agrupar por días reales
    by_day: Dict[str, List[Tuple[bool, float]]] = defaultdict(list)
    for ep, _sym, won, r_net in stream:
        by_day[session_date_ccs(ep)].append((won, r_net))

    real_day_keys = sorted(by_day.keys())
    real_days_outcomes = [by_day[d] for d in real_day_keys]
    day_lengths = np.array([len(x) for x in real_days_outcomes], dtype=np.int64)

    # Construir 30,000 días simulados (1,000 meses x 30 días) pareados con seed fija
    rng = np.random.default_rng(MC_SEED)
    pool_won = np.array([e[2] for e in stream], dtype=bool)
    pool_ratio = np.array([e[3] for e in stream], dtype=np.float64)
    n_pool = len(stream)

    total_mc_days = MC_MONTHS * DAYS_PER_MONTH
    sampled_lengths = rng.choice(day_lengths, size=total_mc_days, replace=True)
    mc_days: List[List[Tuple[bool, float]]] = []
    for L in sampled_lengths:
        idxs = rng.integers(0, n_pool, size=int(L))
        mc_days.append([(bool(pool_won[j]), float(pool_ratio[j])) for j in idxs])

    logger.info(f"Evaluando {len(TRAILING_VARIANTS)} diseños de Trailing Stop en {total_mc_days} sesiones MC...")

    results = []
    for name, fn in TRAILING_VARIANTS:
        r_real = eval_real_days(real_days_outcomes, ladder, fn)
        r_mc = eval_monte_carlo(mc_days, ladder, fn)
        results.append({"name": name, **r_real, **r_mc})

    # Ordenar por Ratio Retorno/Drawdown (Calmar MC) descendente
    results.sort(key=lambda x: x["mc_calmar"], reverse=True)

    headers = [
        "Diseño Trailing Stop (MTF 1.60:1 4P)",
        "P&L Mensual Prom MC ($)",
        "% Meses Ganadores MC",
        "Drawdown Prom MC ($)",
        "Peor DD P95 MC ($)",
        "Retorno / DD (Calmar)",
        "% Días Win / BE / Loss MC",
        "P&L 31d Real ($)",
        "DD 31d Real ($)",
        "31d Real (W/BE/L)",
    ]
    rows = []
    for r in results:
        rows.append([
            r["name"],
            r["mc_avg_pnl"],
            r["mc_pct_pos_months"],
            r["mc_avg_dd"],
            r["mc_p95_dd"],
            r["mc_calmar"],
            f"{r['mc_pct_win_days']}% / {r['mc_pct_be_days']}% / {r['mc_pct_loss_days']}%",
            r["real_pnl"],
            r["real_dd"],
            f"{r['real_wins']} / {r['real_bes']} / {r['real_losses']}",
        ])

    meta_headers = ["Métrica Base Stream MTF 1.60:1", "Valor"]
    meta_rows = [
        ["Días históricos reales", len(real_day_keys)],
        ["Trades totales (1 a la vez)", len(stream)],
        ["Win Rate real stream (%)", round(win_rate, 2)],
        ["Pago neto promedio real", f"{avg_r:.2f}:1"],
        ["Expectativa real ($/$1)", round(ev_unit, 4)],
        ["Escalera 4P BE ($50)", " -> ".join(f"${x:.2f}" for x in ladder)],
        ["Meses simulados Monte Carlo", f"{MC_MONTHS} meses ({total_mc_days:,} sesiones diarias)"],
    ]

    logger.info("Subiendo resultados a Google Sheets...")
    push_tab("Monte Carlo Trailing (MTF)", headers, rows)
    push_tab("Resumen Base MC", meta_headers, meta_rows)
    logger.info("¡Análisis Monte Carlo completado!")


if __name__ == "__main__":
    asyncio.run(run_trailing_mc())
