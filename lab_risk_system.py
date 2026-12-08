import asyncio
import logging
from typing import Dict, List, Tuple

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
from lab_mult_opt import simulate_trade_custom

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_risk_system")

TARGET_MARKETS = [
    ("frxXAUUSD", "Forex/Oro"),
    ("frxGBPUSD", "Forex/Oro"),
]

CAPITAL_INICIAL = 1000.0
MC_YEARS = 1000
MIN_STAKE = 2.0   # Deriv permite desde $1 en Multipliers
MAX_STAKE = 500.0 # Techo prudente de liquidez por trade


def compute_exact_kelly(r_returns: np.ndarray) -> float:
    """
    Calcula la fracción exacta de Kelly f* que maximiza E[ln(1 + f * R)]
    sobre la distribución empírica multi-resultado (Trailing Holgado).
    """
    best_f = 0.0
    best_g = -1e9
    for f in np.linspace(0.001, 0.30, 300):
        factors = 1.0 + f * r_returns
        if np.any(factors <= 0.01):
            break
        g = float(np.mean(np.log(factors)))
        if g > best_g:
            best_g = g
            best_f = float(f)
    return best_f if best_g > 0 else 0.0


def simulate_risk_system(
    samples: np.ndarray,
    system_id: str,
    kelly_f: float,
) -> dict:
    """
    Simula 1,000 años completos de interés compuesto (arrancando en $1,000)
    sobre la misma matriz pareada `samples` (MC_YEARS x trades_per_year) de retornos en R.
    """
    n_years, n_trades = samples.shape
    end_bals = np.empty(n_years, dtype=float)
    max_dds_pct = np.empty(n_years, dtype=float)

    tiers_dd = [0.020, 0.015, 0.010, 0.005]  # 2.0% -> 1.5% -> 1.0% -> 0.5%

    for y in range(n_years):
        bal = CAPITAL_INICIAL
        peak = CAPITAL_INICIAL
        max_dd_pct = 0.0
        tier_idx = 0

        for i in range(n_trades):
            if bal < MIN_STAKE:
                bal = 0.0
                max_dd_pct = 100.0
                break

            dd_pct = (peak - bal) / peak if peak > 0 else 0.0

            if system_id == "fixed_10":
                stake = 10.0
            elif system_id == "comp_15":
                stake = bal * 0.015
            elif system_id == "comp_20":
                stake = bal * 0.020
            elif system_id == "kelly_q":
                stake = bal * max(0.005, kelly_f * 0.25)
            elif system_id == "kelly_h":
                stake = bal * max(0.005, kelly_f * 0.50)
            elif system_id == "dd_ladder":
                # Escalera defensiva por % de drawdown desde el pico + compuesto
                if dd_pct < 0.03:
                    pct = 0.020
                elif dd_pct < 0.06:
                    pct = 0.015
                elif dd_pct < 0.10:
                    pct = 0.010
                else:
                    pct = 0.005
                stake = bal * pct
            elif system_id == "streak_ladder":
                # Tu idea por pérdidas/ganadas: baja escalón al perder, sube al ganar, reset en pico
                stake = bal * tiers_dd[tier_idx]
            elif system_id == "cppi_15":
                # CPPI institucional: piso duro -15% desde pico, arriesga 15% del colchón
                floor = peak * 0.85
                cushion = max(0.0, bal - floor)
                stake = min(bal * 0.030, cushion * 0.15)
            elif system_id == "house_money":
                # Asimétrico: base 1.5%, en ganancias (>+3% sobre inicio) sube a 2.5%, en DD baja a 1%->0.5%
                if dd_pct >= 0.08:
                    pct = 0.005
                elif dd_pct >= 0.03:
                    pct = 0.010
                elif bal >= CAPITAL_INICIAL * 1.03 and dd_pct < 0.01:
                    pct = 0.025
                else:
                    pct = 0.015
                stake = bal * pct
            else:
                stake = 10.0

            stake = min(MAX_STAKE, max(MIN_STAKE, stake))
            r_ret = float(samples[y, i])
            bal += stake * r_ret

            if bal >= peak:
                peak = bal
                tier_idx = 0
            else:
                if r_ret < -0.05:
                    tier_idx = min(len(tiers_dd) - 1, tier_idx + 1)
                elif r_ret > 0.05:
                    tier_idx = max(0, tier_idx - 1)

            cur_dd = (peak - bal) / peak * 100.0 if peak > 0 else 100.0
            if cur_dd > max_dd_pct:
                max_dd_pct = cur_dd

        end_bals[y] = bal
        max_dds_pct[y] = max_dd_pct

    med_bal = float(np.median(end_bals))
    med_ret_pct = (med_bal - CAPITAL_INICIAL) / CAPITAL_INICIAL * 100.0
    p05_bal = float(np.percentile(end_bals, 5))
    p95_bal = float(np.percentile(end_bals, 95))
    pct_pos = float(np.mean(end_bals > CAPITAL_INICIAL) * 100.0)
    avg_dd = float(np.mean(max_dds_pct))
    p95_dd = float(np.percentile(max_dds_pct, 95))
    prob_dd20 = float(np.mean(max_dds_pct >= 20.0) * 100.0)
    calmar = med_ret_pct / avg_dd if avg_dd > 0 else 0.0

    return {
        "med_bal": round(med_bal, 2),
        "med_ret_pct": round(med_ret_pct, 1),
        "p05_bal": round(p05_bal, 2),
        "p95_bal": round(p95_bal, 2),
        "pct_pos": round(pct_pos, 1),
        "avg_dd": round(avg_dd, 1),
        "p95_dd": round(p95_dd, 1),
        "prob_dd20": round(prob_dd20, 1),
        "calmar": round(calmar, 2),
    }


async def run_risk_system_lab():
    logger.info("Iniciando Laboratorio Cuantitativo de Gestión de Riesgo (Oro/GBP MTF 15m + Trailing Holgado)...")
    req_counter = [0]
    all_trades: List[Tuple[int, str, float]] = []
    cal_summary: List[str] = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym, group in TARGET_MARKETS:
            cal, status = await calibrate_multiplier(ws, sym, req_counter)
            if not cal:
                logger.warning("%s: %s", sym, status)
                continue
            cal_summary.append(f"{sym}: x{cal['multiplier']} ({cal['comm_pct_stake']:.2f}%)")
            await asyncio.sleep(0.5)
            candles = await fetch_candles_15m_long(ws, sym, DAYS_365, req_counter)
            if len(candles) < 500:
                logger.warning("%s: solo %d velas", sym, len(candles))
                continue

            span_d = (int(candles[-1]["epoch"]) - int(candles[0]["epoch"])) / 86400.0
            logger.info(
                "%s | x%d | Comm=%.2f%% | %d velas 15m (~%.0f días)",
                sym, cal["multiplier"], cal["comm_pct_stake"], len(candles), span_d,
            )

            epochs = np.array([int(cd["epoch"]) for cd in candles], dtype=np.int64)
            o = np.array([float(cd["open"]) for cd in candles], dtype=float)
            h = np.array([float(cd["high"]) for cd in candles], dtype=float)
            l = np.array([float(cd["low"]) for cd in candles], dtype=float)
            c = np.array([float(cd["close"]) for cd in candles], dtype=float)
            ind = compute_indicators(epochs, o, h, l, c)

            sigs = strat_1_mtf_macd_adx(o, h, l, c, ind)
            busy_until = -1
            for idx, d in sigs:
                if idx <= busy_until:
                    continue
                res, exit_idx = simulate_trade_custom(
                    idx, d, h, l, c, cal["multiplier"], cal["commission"], "trail_holgado", group
                )
                if res is not None:
                    all_trades.append((int(epochs[exit_idx]), sym, float(res) / STAKE))
                    busy_until = exit_idx

    all_trades.sort(key=lambda x: x[0])
    if len(all_trades) < 30:
        logger.error("Muy pocos trades (%d) para análisis cuantitativo.", len(all_trades))
        return

    r_arr = np.array([t[2] for t in all_trades], dtype=float)
    span_days = max(30.0, (all_trades[-1][0] - all_trades[0][0]) / 86400.0)
    trades_per_year = max(50, int(round(len(r_arr) * (365.0 / span_days))))
    ev_r = float(np.mean(r_arr))
    kelly_f = compute_exact_kelly(r_arr)

    logger.info(
        "Pool real Oro/GBP: %d trades en %.0f días (~%d trades/año) | EV=%+.4fR | Kelly exacto=%.2f%%",
        len(r_arr), span_days, trades_per_year, ev_r, kelly_f * 100.0,
    )

    # Generar 1,000 años simulados pareados
    rng = np.random.default_rng(MC_SEED)
    samples = rng.choice(r_arr, size=(MC_YEARS, trades_per_year), replace=True)

    systems = [
        ("1. Control: Fijo $10 (sin compuesto)", "fixed_10"),
        ("2. Compuesto Puro 1.5% del balance", "comp_15"),
        ("3. Compuesto Puro 2.0% del balance", "comp_20"),
        (f"4. Kelly 1/4 ({kelly_f * 25:.2f}% del balance)", "kelly_q"),
        (f"5. Kelly 1/2 ({kelly_f * 50:.2f}% del balance)", "kelly_h"),
        ("6. Escalera por Drawdown (2%->1.5%->1%->0.5%)", "dd_ladder"),
        ("7. Tu Sistema por Rachas (2%->1.5%->1%->0.5%, reset pico)", "streak_ladder"),
        ("8. CPPI Institucional (Piso -15% pico, 15% del colchón)", "cppi_15"),
        ("9. Asimétrico House Money (1.5% base | 2.5% pico | 0.5% DD)", "house_money"),
    ]

    risk_rows = []
    for label, sid in systems:
        st = simulate_risk_system(samples, sid, kelly_f)
        risk_rows.append([
            label,
            st["med_bal"],
            f"{st['med_ret_pct']:+.1f}%",
            st["p05_bal"],
            st["p95_bal"],
            f"{st['pct_pos']:.1f}%",
            f"{st['avg_dd']:.1f}%",
            f"{st['p95_dd']:.1f}%",
            f"{st['prob_dd20']:.1f}%",
            st["calmar"],
        ])

    risk_rows.sort(key=lambda r: r[9], reverse=True)

    # Diagnóstico de la distribución real de salidas
    cnt_loss = int(np.sum(r_arr < -0.5))
    cnt_be = int(np.sum(np.abs(r_arr) <= 0.1))
    cnt_p12 = int(np.sum((r_arr > 0.1) & (r_arr < 2.0)))
    cnt_p25 = int(np.sum((r_arr >= 2.0) & (r_arr < 3.5)))
    cnt_p40 = int(np.sum((r_arr >= 3.5) & (r_arr < 5.0)))
    cnt_p60 = int(np.sum(r_arr >= 5.0))

    diag_rows = [
        ["Mercados y Multiplicador real usado", " | ".join(cal_summary)],
        ["Días históricos reales descargados", round(span_days, 1)],
        ["Trades reales totales (Trailing Holgado)", len(r_arr)],
        ["Ritmo anual estimado (trades/año)", trades_per_year],
        ["Expectativa real promedio (EV en R)", f"{ev_r:+.4f}R"],
        ["Kelly Exacto (f* óptimo matemático)", f"{kelly_f * 100:.2f}%"],
        ["Kelly 1/4 (conservador institucional)", f"{kelly_f * 25:.2f}%"],
        ["Kelly 1/2 (equilibrado)", f"{kelly_f * 50:.2f}%"],
        ["Distribución salidas (-1R / 0R / +1.2R / +2.5R / +4R / +6R)",
         f"{cnt_loss} / {cnt_be} / {cnt_p12} / {cnt_p25} / {cnt_p40} / {cnt_p60}"],
        ["Capital inicial simulación", f"${CAPITAL_INICIAL:,.0f} (1,000 años Monte Carlo)"],
    ]

    logger.info("Subiendo resultados a Google Sheets...")
    push_tab(
        "Sistema Riesgo (1000 Años MC)",
        [
            "Sistema de Gestión de Riesgo ($1,000 inicial)",
            "Balance 1 Año Med ($)", "Retorno Anual Med", "Peor 5% Año ($)",
            "Mejor 5% Año ($)", "% Años Verdes", "DD Máx Prom",
            "Peor DD P95", "Prob DD >=20%", "Calmar Anual",
        ],
        risk_rows,
    )
    push_tab("Diagnóstico OroGBP + Kelly", ["Métrica Real", "Valor"], diag_rows)
    logger.info("¡Laboratorio de Gestión de Riesgo completado!")


if __name__ == "__main__":
    asyncio.run(run_risk_system_lab())
