import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import websockets

from lab_contexto import DERIV_WS_URL, push_tab
from lab_multipliers import (
    STAKE,
    MC_MONTHS,
    MC_SEED,
    calibrate_multiplier,
    compute_indicators,
    strat_1_mtf_macd_adx,
    strat_4_squeeze_breakout,
)
from lab_mult_365 import DAYS_365, fetch_candles_15m_long

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_mult_opt")

PORTFOLIO_MARKETS: List[Tuple[str, str]] = [
    ("1HZ100V", "Sintéticos"),
    ("1HZ75V", "Sintéticos"),
    ("R_75", "Sintéticos"),
    ("frxXAUUSD", "Forex/Oro"),
    ("frxGBPUSD", "Forex/Oro"),
]

CAPITAL_INICIAL = 500.0


def simulate_trade_custom(
    idx: int,
    direction: str,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    mult: int,
    comm: float,
    mode: str,
    group: str,
) -> Tuple[Optional[float], int]:
    """
    Simula un trade real de Deriv Multiplier en velas 15m con trailing progresivo dentro del trade.
    Conservador: si en una misma vela tocan el SL actual y el siguiente objetivo, cuenta SL primero.
    Retorna (pnl_usd_sobre_$10, exit_idx).
    """
    n = len(c)
    entry = c[idx]
    denom = STAKE * mult

    def price_for_pnl(target_pnl: float) -> float:
        delta_pct = (target_pnl + comm) / denom
        return entry * (1.0 + delta_pct) if direction == "UP" else entry * (1.0 - delta_pct)

    # Configurar reglas según modo
    if mode == "base":
        if group == "Sintéticos":
            tp_usd = 20.0
            steps = [(10.0, 0.0)]  # al tocar +$10 -> SL $0
        else:
            tp_usd = 15.0
            steps = []
    elif mode == "trail_escalera":
        tp_usd = 60.0
        steps = [(10.0, 0.0), (20.0, 10.0), (30.0, 20.0), (40.0, 30.0), (50.0, 40.0)]
    elif mode == "trail_apretado":
        tp_usd = 40.0
        steps = [(10.0, 0.0), (15.0, 8.0), (20.0, 14.0), (25.0, 19.0), (30.0, 24.0)]
    elif mode == "trail_holgado":
        tp_usd = 60.0
        steps = [(12.0, 0.0), (25.0, 12.0), (40.0, 25.0)]
    else:
        tp_usd = 20.0
        steps = [(10.0, 0.0)]

    cur_sl_pnl = -STAKE
    sl_price = price_for_pnl(cur_sl_pnl)
    tp_price = price_for_pnl(tp_usd)
    step_idx = 0

    for j in range(idx + 1, n):
        hi, lo = h[j], l[j]
        if direction == "UP":
            if lo <= sl_price:
                return cur_sl_pnl, j
            if hi >= tp_price:
                return tp_usd, j
            while step_idx < len(steps) and hi >= price_for_pnl(steps[step_idx][0]):
                cur_sl_pnl = steps[step_idx][1]
                sl_price = price_for_pnl(cur_sl_pnl)
                step_idx += 1
        else:
            if hi >= sl_price:
                return cur_sl_pnl, j
            if lo <= tp_price:
                return tp_usd, j
            while step_idx < len(steps) and lo <= price_for_pnl(steps[step_idx][0]):
                cur_sl_pnl = steps[step_idx][1]
                sl_price = price_for_pnl(cur_sl_pnl)
                step_idx += 1

    return None, n - 1


def eval_portfolio_mode(
    market_data: list,
    exit_mode: str,
    filter_session_fx: bool,
) -> Dict[str, List[Tuple[int, float]]]:
    """
    Evalúa el portafolio completo bajo un perfil de salida y filtro de sesión opcional (07:00-17:00 UTC).
    Retorna trades (exit_epoch, pnl_$10) agrupados en 'Sintéticos', 'Forex/Oro' y 'Portafolio'.
    """
    out = {"Sintéticos": [], "Forex/Oro": [], "Portafolio": []}

    for sym, group, cal, epochs, o, h, l, c, ind in market_data:
        sigs = strat_4_squeeze_breakout(o, h, l, c, ind) if group == "Sintéticos" else strat_1_mtf_macd_adx(o, h, l, c, ind)
        busy_until = -1
        for idx, d in sigs:
            if idx <= busy_until:
                continue
            if filter_session_fx and group == "Forex/Oro":
                hr_utc = datetime.fromtimestamp(int(epochs[idx]), tz=timezone.utc).hour
                if hr_utc < 7 or hr_utc >= 17:
                    continue
            res, exit_idx = simulate_trade_custom(
                idx, d, h, l, c, cal["multiplier"], cal["commission"], exit_mode, group
            )
            if res is not None:
                ev = (int(epochs[exit_idx]), float(res))
                out[group].append(ev)
                out["Portafolio"].append(ev)
                busy_until = exit_idx

    for k in out:
        out[k].sort(key=lambda x: x[0])
    return out


def stats_and_mc(trades: List[Tuple[int, float]]) -> dict:
    if len(trades) < 20:
        return {}
    pnls = np.array([t[1] for t in trades], dtype=float)
    n = len(pnls)
    span_days = max(30.0, (trades[-1][0] - trades[0][0]) / 86400.0)
    trades_per_month = max(10, int(round(n * (30.0 / span_days))))

    wins = int(np.sum(pnls > 0.5))
    bes = int(np.sum(np.abs(pnls) <= 0.5))
    losses = int(np.sum(pnls < -0.5))
    total_pnl = float(np.sum(pnls))
    ev = total_pnl / (n * STAKE)

    eq = np.cumsum(pnls)
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    real_dd = float(np.max(pk - eq))

    # Monte Carlo 1,000 meses (30 días)
    rng = np.random.default_rng(MC_SEED)
    m_pnls = np.empty(MC_MONTHS, dtype=float)
    m_dds = np.empty(MC_MONTHS, dtype=float)
    for m in range(MC_MONTHS):
        samp = rng.choice(pnls, size=trades_per_month, replace=True)
        m_pnls[m] = float(np.sum(samp))
        meq = np.cumsum(samp)
        mpk = np.maximum.accumulate(np.insert(meq, 0, 0.0))[1:]
        m_dds[m] = float(np.max(mpk - meq))

    avg_m = float(np.mean(m_pnls))
    pct_pos = float(np.mean(m_pnls > 0.0) * 100.0)
    avg_dd = float(np.mean(m_dds))
    p95_dd = float(np.percentile(m_dds, 95))
    calmar = avg_m / avg_dd if avg_dd > 0 else 0.0

    return {
        "n": n,
        "wbl": f"{wins}/{bes}/{losses}",
        "ev": round(ev, 4),
        "real_pnl": round(total_pnl, 2),
        "real_dd": round(real_dd, 2),
        "tr_mes": trades_per_month,
        "mc_pnl": round(avg_m, 2),
        "mc_pos": round(pct_pos, 1),
        "mc_dd": round(avg_dd, 2),
        "mc_p95": round(p95_dd, 2),
        "mc_calmar": round(calmar, 2),
    }


def eval_risk_plans_mc(trades: List[Tuple[int, float]]) -> List[list]:
    """
    Compara 5 planes de gestión de riesgo/capital sobre el portafolio ganador
    en 1,000 meses simulados pareados (misma secuencia de trades para todos).
    """
    pnls_unit = np.array([t[1] / STAKE for t in trades], dtype=float)  # retorno en R (ej. +2.0, 0.0, -1.0)
    span_days = max(30.0, (trades[-1][0] - trades[0][0]) / 86400.0)
    tr_per_day = max(1, int(round(len(pnls_unit) / span_days)))
    tr_per_month = tr_per_day * 30

    rng = np.random.default_rng(MC_SEED)
    # Matriz pareada: MC_MONTHS x tr_per_month
    samples = rng.choice(pnls_unit, size=(MC_MONTHS, tr_per_month), replace=True)

    plans = [
        ("1. Stake Fijo ($10 siempre)", "fixed"),
        ("2. Freno Anti-Racha (2 pérdidas -> baja a $5 hasta ganar)", "anti_streak"),
        ("3. Freno Diario (-$30 máx/día -> pausa hasta mañana)", "daily_stop"),
        ("4. Compuesto 2% ($500 base, rango $5-$40)", "compound_2"),
        ("5. Compuesto 2% + Freno Anti-Racha (1% tras 2 pérdidas)", "compound_anti"),
    ]

    rows = []
    for label, ptype in plans:
        m_pnls = np.empty(MC_MONTHS, dtype=float)
        m_dds = np.empty(MC_MONTHS, dtype=float)

        for m in range(MC_MONTHS):
            bal = CAPITAL_INICIAL
            peak_bal = CAPITAL_INICIAL
            max_dd = 0.0
            consec_losses = 0
            day_pnl = 0.0
            day_stopped = False

            for i in range(tr_per_month):
                if i % tr_per_day == 0:
                    day_pnl = 0.0
                    day_stopped = False

                if ptype == "daily_stop" and day_stopped:
                    continue

                if ptype == "fixed":
                    stake = 10.0
                elif ptype == "anti_streak":
                    stake = 5.0 if consec_losses >= 2 else 10.0
                elif ptype == "daily_stop":
                    stake = 10.0
                elif ptype == "compound_2":
                    stake = min(40.0, max(5.0, bal * 0.02))
                else:  # compound_anti
                    pct = 0.01 if consec_losses >= 2 else 0.02
                    stake = min(40.0, max(5.0, bal * pct))

                r_mult = samples[m, i]
                delta = stake * r_mult
                bal += delta
                day_pnl += delta

                if r_mult < -0.05:
                    consec_losses += 1
                elif r_mult > 0.05:
                    consec_losses = 0

                if ptype == "daily_stop" and day_pnl <= -29.5:
                    day_stopped = True

                if bal > peak_bal:
                    peak_bal = bal
                dd = peak_bal - bal
                if dd > max_dd:
                    max_dd = dd

            m_pnls[m] = bal - CAPITAL_INICIAL
            m_dds[m] = max_dd

        avg_m = float(np.mean(m_pnls))
        pct_pos = float(np.mean(m_pnls > 0.0) * 100.0)
        avg_dd = float(np.mean(m_dds))
        p95_dd = float(np.percentile(m_dds, 95))
        calmar = avg_m / avg_dd if avg_dd > 0 else 0.0
        rows.append([
            label,
            round(avg_m, 2),
            round(pct_pos, 1),
            round(avg_dd, 2),
            round(p95_dd, 2),
            round(calmar, 2),
        ])

    rows.sort(key=lambda r: r[5], reverse=True)
    return rows


async def run_mult_opt():
    logger.info("Iniciando Optimizador de Trailing & Gestión para Deriv Multipliers...")
    req_counter = [0]
    market_data = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym, group in PORTFOLIO_MARKETS:
            cal, status = await calibrate_multiplier(ws, sym, req_counter)
            if not cal:
                logger.warning("%s (%s): %s", sym, group, status)
                continue
            candles = await fetch_candles_15m_long(ws, sym, DAYS_365, req_counter)
            if len(candles) < 1000:
                continue
            logger.info("%s (%s) | x%d | Comm=%.2f%% | %d velas", sym, group, cal["multiplier"], cal["comm_pct_stake"], len(candles))
            epochs = np.array([int(cd["epoch"]) for cd in candles], dtype=np.int64)
            o = np.array([float(cd["open"]) for cd in candles], dtype=float)
            h = np.array([float(cd["high"]) for cd in candles], dtype=float)
            l = np.array([float(cd["low"]) for cd in candles], dtype=float)
            c = np.array([float(cd["close"]) for cd in candles], dtype=float)
            ind = compute_indicators(epochs, o, h, l, c)
            market_data.append((sym, group, cal, epochs, o, h, l, c, ind))

    configs = [
        ("A1. Base Actual (Squeeze 2:1+BE | Oro 1.5:1)", "base", False),
        ("A2. Trailing Escalera (+$10->0, +$20->10, +$30->20...)", "trail_escalera", False),
        ("A3. Trailing Apretado (+$10->0, +$15->8, +$20->14...)", "trail_apretado", False),
        ("A4. Trailing Holgado (+$12->0, +$25->12, +$40->25)", "trail_holgado", False),
        ("A5. Base Actual + Filtro Londres/NY (Oro/GBP)", "base", True),
        ("A6. Trailing Escalera + Filtro Londres/NY (Oro/GBP)", "trail_escalera", True),
    ]

    exit_rows = []
    best_calmar = -999.0
    best_portfolio_trades: List[Tuple[int, float]] = []
    best_cfg_name = ""

    for cfg_name, emode, fx_sess in configs:
        res_map = eval_portfolio_mode(market_data, emode, fx_sess)
        for scope in ["Portafolio", "Sintéticos", "Forex/Oro"]:
            st = stats_and_mc(res_map[scope])
            if not st:
                continue
            exit_rows.append([
                scope,
                cfg_name,
                st["n"],
                st["wbl"],
                st["ev"],
                st["real_pnl"],
                st["real_dd"],
                st["tr_mes"],
                st["mc_pnl"],
                st["mc_pos"],
                st["mc_dd"],
                st["mc_p95"],
                st["mc_calmar"],
            ])
            if scope == "Portafolio" and st["mc_calmar"] > best_calmar:
                best_calmar = st["mc_calmar"]
                best_portfolio_trades = res_map["Portafolio"]
                best_cfg_name = cfg_name

    # Ordenar por Scope (Portafolio primero) y Calmar MC descendente
    scope_order = {"Portafolio": 0, "Sintéticos": 1, "Forex/Oro": 2}
    exit_rows.sort(key=lambda r: (scope_order[r[0]], -r[12]))

    logger.info("Mejor configuración de salida para Portafolio: %s (Calmar MC=%.2f)", best_cfg_name, best_calmar)
    risk_rows = eval_risk_plans_mc(best_portfolio_trades)

    push_tab(
        "Optimizador Salida Multipliers",
        [
            "Alcance", "Configuración Salida / Trailing", "Trades", "W/BE/L",
            "EV ($/$1)", "P&L Real ($)", "DD Real ($)", "Trades/Mes",
            "P&L Mensual MC ($)", "% Meses Verdes MC", "DD Prom MC ($)",
            "Peor DD P95 MC ($)", "Calmar MC",
        ],
        exit_rows,
    )
    push_tab(
        "Optimizador Gestión Multipliers",
        [
            f"Plan Gestión (sobre {best_cfg_name[:28]})",
            "P&L Mensual Prom MC ($)", "% Meses Verdes MC",
            "DD Prom MC ($)", "Peor DD P95 MC ($)", "Calmar MC",
        ],
        risk_rows,
    )
    logger.info("¡Optimización de Multipliers completada!")


if __name__ == "__main__":
    asyncio.run(run_mult_opt())
