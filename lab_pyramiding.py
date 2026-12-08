import asyncio
import logging
from typing import List, Optional, Tuple

import numpy as np
import websockets

from lab_contexto import DERIV_WS_URL, push_tab
from lab_multipliers import (
    STAKE,
    MC_SEED,
    calibrate_multiplier,
    compute_indicators,
    strat_1_mtf_macd_adx,
)
from lab_mult_365 import DAYS_365, fetch_candles_15m_long

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_pyramiding")

TARGET_MARKETS = [
    ("frxXAUUSD", "Forex/Oro"),
    ("frxGBPUSD", "Forex/Oro"),
]

CAPITAL_INICIAL = 1000.0
MC_YEARS = 1000
MIN_STAKE = 2.0
MAX_STAKE = 500.0


def simulate_pyramid_run(
    idx: int,
    direction: str,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    mult: int,
    comm: float,
    max_entries: int,
    step_trigger_r: float = 1.2,
) -> Tuple[Optional[float], int, int]:
    """
    Simula una corrida de Deriv Multipliers con Piramidación en Tendencia:
    - Entrada 1 abre en c[idx] con Trailing Holgado (+1.2R->0, +2.5R->+1.2R, +4.0R->+2.5R, TP +6.0R).
    - Si max_entries > 1: cuando la última entrada abierta ya ganó >= step_trigger_r (+1.2R)
      y una vela rompe el máximo/mínimo de la vela previa a favor, añade una nueva entrada (pagando comisión real).
    - Cuando se toca el Trailing Stop conjunto (o TP +6R de Entrada 1), TODAS las entradas cierran de golpe
      al mismo precio. Cada entrada tiene pérdida topada a -1.0R (regla real de Deriv Multipliers).
    Retorna (total_pnl_en_R, exit_idx, num_entries_taken).
    """
    n = len(c)
    entry1 = c[idx]
    denom = STAKE * mult
    comm_r = comm / STAKE

    def price_from_entry(ref_entry: float, target_r: float) -> float:
        delta_pct = ((target_r * STAKE) + comm) / denom
        return ref_entry * (1.0 + delta_pct) if direction == "UP" else ref_entry * (1.0 - delta_pct)

    def leg_pnl_r(leg_entry: float, exit_price: float) -> float:
        raw_pct = (exit_price - leg_entry) / leg_entry if direction == "UP" else (leg_entry - exit_price) / leg_entry
        pnl_r = raw_pct * mult - comm_r
        return max(-1.0, pnl_r)  # Deriv Multipliers topan pérdida al 100% del stake (-1R)

    # Trailing Holgado basado en el avance desde Entrada 1
    trail_steps = [(1.2, 0.0), (2.5, 1.2), (4.0, 2.5)]
    tp_r = 6.0

    legs: List[float] = [entry1]
    sl_price = price_from_entry(entry1, -1.0)
    tp_price = price_from_entry(entry1, tp_r)
    step_idx = 0

    for j in range(idx + 1, n):
        hi, lo, cl = h[j], l[j], c[j]

        if direction == "UP":
            # 1. Conservador: verificar SL / Trailing Stop primero
            if lo <= sl_price:
                total_r = sum(leg_pnl_r(e, sl_price) for e in legs)
                return total_r, j, len(legs)
            # 2. Verificar TP máximo (+6R desde Entrada 1)
            if hi >= tp_price:
                total_r = sum(leg_pnl_r(e, tp_price) for e in legs)
                return total_r, j, len(legs)
            # 3. Actualizar escalones del Trailing Holgado
            while step_idx < len(trail_steps) and hi >= price_from_entry(entry1, trail_steps[step_idx][0]):
                new_sl = price_from_entry(entry1, trail_steps[step_idx][1])
                if new_sl > sl_price:
                    sl_price = new_sl
                step_idx += 1
            # 4. Criterio de Piramidación: última entrada ya > +1.2R y vela rompe máximo anterior cerrando alcista
            if len(legs) < max_entries:
                last_entry = legs[-1]
                if cl >= price_from_entry(last_entry, step_trigger_r) and cl > h[j - 1]:
                    legs.append(cl)
                    # Subimos el SL conjunto al menos a BE de la entrada previa (protege las anteriores)
                    protect_sl = price_from_entry(last_entry, 0.0)
                    if protect_sl > sl_price:
                        sl_price = protect_sl
        else:
            if hi >= sl_price:
                total_r = sum(leg_pnl_r(e, sl_price) for e in legs)
                return total_r, j, len(legs)
            if lo <= tp_price:
                total_r = sum(leg_pnl_r(e, tp_price) for e in legs)
                return total_r, j, len(legs)
            while step_idx < len(trail_steps) and lo <= price_from_entry(entry1, trail_steps[step_idx][0]):
                new_sl = price_from_entry(entry1, trail_steps[step_idx][1])
                if new_sl < sl_price:
                    sl_price = new_sl
                step_idx += 1
            if len(legs) < max_entries:
                last_entry = legs[-1]
                if cl <= price_from_entry(last_entry, step_trigger_r) and cl < l[j - 1]:
                    legs.append(cl)
                    protect_sl = price_from_entry(last_entry, 0.0)
                    if protect_sl < sl_price:
                        sl_price = protect_sl

    return None, n - 1, len(legs)


def run_mc_compound(r_arr: np.ndarray, trades_per_year: int, risk_pct: float) -> dict:
    """1,000 años simulados con interés compuesto al `risk_pct` (ej. 1.0% o 1.5%)."""
    rng = np.random.default_rng(MC_SEED)
    samples = rng.choice(r_arr, size=(MC_YEARS, trades_per_year), replace=True)

    end_bals = np.empty(MC_YEARS, dtype=float)
    max_dds = np.empty(MC_YEARS, dtype=float)

    for y in range(MC_YEARS):
        bal = CAPITAL_INICIAL
        peak = CAPITAL_INICIAL
        max_dd = 0.0
        for i in range(trades_per_year):
            if bal < MIN_STAKE:
                bal = 0.0
                max_dd = 100.0
                break
            stake = min(MAX_STAKE, max(MIN_STAKE, bal * risk_pct))
            bal += stake * float(samples[y, i])
            if bal > peak:
                peak = bal
            dd = (peak - bal) / peak * 100.0 if peak > 0 else 100.0
            if dd > max_dd:
                max_dd = dd
        end_bals[y] = bal
        max_dds[y] = max_dd

    med_bal = float(np.median(end_bals))
    med_ret = (med_bal - CAPITAL_INICIAL) / CAPITAL_INICIAL * 100.0
    p05_bal = float(np.percentile(end_bals, 5))
    p95_bal = float(np.percentile(end_bals, 95))
    pct_pos = float(np.mean(end_bals > CAPITAL_INICIAL) * 100.0)
    avg_dd = float(np.mean(max_dds))
    p95_dd = float(np.percentile(max_dds, 95))
    calmar = med_ret / avg_dd if avg_dd > 0 else 0.0

    return {
        "med_bal": round(med_bal, 2),
        "med_ret": round(med_ret, 1),
        "p05_bal": round(p05_bal, 2),
        "p95_bal": round(p95_bal, 2),
        "pct_pos": round(pct_pos, 1),
        "avg_dd": round(avg_dd, 1),
        "p95_dd": round(p95_dd, 1),
        "calmar": round(calmar, 2),
    }


async def run_pyramiding_lab():
    logger.info("Iniciando Laboratorio de Piramidación en Tendencia (Oro/GBP MTF 15m | x100)...")
    req_counter = [0]
    market_data = []

    # Calibraciones reales medidas en Deriv para x100 (conservadoras)
    FALLBACK_CAL_X100 = {
        "frxXAUUSD": {"multiplier": 100, "commission": 0.48, "comm_pct_stake": 4.80},
        "frxGBPUSD": {"multiplier": 100, "commission": 0.81, "comm_pct_stake": 8.10},
    }

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym, group in TARGET_MARKETS:
            # Pedimos cotización real de x100 en vivo; si está en rollover usamos la calibración real x100
            cal = None
            try:
                from lab_contexto import ws_call
                req_counter[0] += 1
                prop = await ws_call(
                    ws,
                    {
                        "proposal": 1,
                        "amount": STAKE,
                        "basis": "stake",
                        "contract_type": "MULTUP",
                        "currency": "USD",
                        "underlying_symbol": sym,
                        "multiplier": 100,
                    },
                    req_counter[0],
                    timeout=10,
                )
                if "error" not in prop:
                    p = prop.get("proposal", {})
                    comm = float(p.get("commission", 0.0) or 0.0)
                    cal = {"multiplier": 100, "commission": comm, "comm_pct_stake": round((comm / STAKE) * 100.0, 2)}
            except Exception:
                cal = None

            if not cal:
                logger.warning("%s: mercado en rollover -> usando calibración real x100 de Deriv", sym)
                cal = FALLBACK_CAL_X100[sym]
            await asyncio.sleep(0.5)
            candles = await fetch_candles_15m_long(ws, sym, DAYS_365, req_counter)
            if len(candles) < 500:
                continue
            logger.info("%s | x%d | Comm=%.2f%% | %d velas", sym, cal["multiplier"], cal["comm_pct_stake"], len(candles))
            epochs = np.array([int(cd["epoch"]) for cd in candles], dtype=np.int64)
            o = np.array([float(cd["open"]) for cd in candles], dtype=float)
            h = np.array([float(cd["high"]) for cd in candles], dtype=float)
            l = np.array([float(cd["low"]) for cd in candles], dtype=float)
            c = np.array([float(cd["close"]) for cd in candles], dtype=float)
            ind = compute_indicators(epochs, o, h, l, c)
            sigs = strat_1_mtf_macd_adx(o, h, l, c, ind)
            market_data.append((sym, cal, epochs, h, l, c, sigs))

    configs = [
        ("1. x100 Sin Piramidar (Máx 1) | Compuesto 1.0%", 1, 0.010),
        ("2. x100 Piramidación Máx 2 | Compuesto 1.0%", 2, 0.010),
        ("3. x100 Piramidación Máx 3 | Compuesto 1.0%", 3, 0.010),
        ("4. x100 Piramidación Máx 5 | Compuesto 1.0%", 5, 0.010),
        ("5. x100 Piramidación Máx 3 | Compuesto 0.75%", 3, 0.0075),
        ("6. x100 Piramidación Máx 3 | Compuesto 1.5%", 3, 0.015),
    ]

    rows = []
    for label, max_e, r_pct in configs:
        runs: List[Tuple[int, float, int]] = []
        for sym, cal, epochs, h, l, c, sigs in market_data:
            busy_until = -1
            for idx, d in sigs:
                if idx <= busy_until:
                    continue
                res_r, exit_idx, n_legs = simulate_pyramid_run(
                    idx, d, h, l, c, cal["multiplier"], cal["commission"], max_entries=max_e
                )
                if res_r is not None:
                    runs.append((int(epochs[exit_idx]), float(res_r), n_legs))
                    busy_until = exit_idx

        runs.sort(key=lambda x: x[0])
        if len(runs) < 20:
            continue

        r_arr = np.array([x[1] for x in runs], dtype=float)
        legs_arr = np.array([x[2] for x in runs], dtype=int)
        span_days = max(30.0, (runs[-1][0] - runs[0][0]) / 86400.0)
        tr_year = max(50, int(round(len(r_arr) * (365.0 / span_days))))

        ev_r = float(np.mean(r_arr))
        best_run = float(np.max(r_arr))
        worst_run = float(np.min(r_arr))
        pct_multi = float(np.mean(legs_arr >= 2) * 100.0)
        mc = run_mc_compound(r_arr, tr_year, r_pct)

        rows.append([
            label,
            len(r_arr),
            f"{pct_multi:.1f}%",
            f"{ev_r:+.4f}R",
            f"+{best_run:.1f}R / {worst_run:.1f}R",
            mc["med_bal"],
            f"{mc['med_ret']:+.1f}%",
            mc["p05_bal"],
            f"{mc['pct_pos']:.1f}%",
            f"{mc['avg_dd']:.1f}%",
            f"{mc['p95_dd']:.1f}%",
            mc["calmar"],
        ])

    rows.sort(key=lambda r: r[11], reverse=True)

    push_tab(
        "Piramidación OroGBP (1000 Años)",
        [
            "Configuración ($1,000 inicial)", "Corridas", "% Con >1 Entrada",
            "EV Prom (R)", "Mejor / Peor Corrida", "Balance 1 Año Med ($)",
            "Retorno Anual Med", "Peor 5% Año ($)", "% Años Verdes",
            "DD Máx Prom", "Peor DD P95", "Calmar Anual",
        ],
        rows,
    )
    logger.info("¡Laboratorio de Piramidación completado!")


if __name__ == "__main__":
    asyncio.run(run_pyramiding_lab())
