import asyncio
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import websockets

from lab_contexto import DERIV_WS_URL, push_tab
from lab_multipliers import (
    MARKET_GROUPS,
    GRANULARITY,
    STAKE,
    ws_req,
    calibrate_multiplier,
    compute_indicators,
    strat_1_mtf_macd_adx,
    strat_4_squeeze_breakout,
    strat_6_baseline_aleatorio,
    simulate_multiplier_trade,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_mult_365")

DAYS_365 = 365


async def fetch_candles_15m_long(
    ws, symbol: str, days: int, req_counter: List[int]
) -> List[dict]:
    """Descarga hasta `days` días de velas de 15m en bloques de 4,500."""
    now_ep = int(time.time())
    start_ep = now_ep - days * 86400
    end_ep = now_ep
    all_candles: Dict[int, dict] = {}

    for _ in range(12):
        resp = await ws_req(
            ws,
            {
                "ticks_history": symbol,
                "end": str(end_ep),
                "count": 4500,
                "style": "candles",
                "granularity": GRANULARITY,
            },
            req_counter,
        )
        if "error" in resp:
            logger.warning("%s history error: %s", symbol, resp["error"].get("message"))
            break
        candles = resp.get("candles", [])
        if not candles:
            break
        for cd in candles:
            all_candles[int(cd["epoch"])] = cd
        oldest = int(candles[0]["epoch"])
        if oldest <= start_ep or len(candles) < 100:
            break
        end_ep = oldest - GRANULARITY
        await asyncio.sleep(0.25)

    return [all_candles[k] for k in sorted(all_candles.keys()) if k >= start_ep]


def eval_with_timestamps(
    sigs: List[Tuple[int, str]],
    epochs: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    mult: int,
    comm: float,
    tp_usd: float,
    sl_usd: float,
    trailing_be: bool = False,
) -> List[Tuple[int, float]]:
    """Retorna lista de (exit_epoch, pnl_usd) sin solapamiento por símbolo."""
    out: List[Tuple[int, float]] = []
    busy_until = -1
    for idx, d in sigs:
        if idx <= busy_until:
            continue
        res, exit_idx = simulate_multiplier_trade(
            idx, d, h, l, c, mult, comm, tp_usd, sl_usd, trailing_be=trailing_be
        )
        if res is not None:
            out.append((int(epochs[exit_idx]), res))
            busy_until = exit_idx
    return out


def summarize_365(trades: List[Tuple[int, float]]) -> dict:
    if not trades:
        return {}
    trades_sorted = sorted(trades, key=lambda x: x[0])
    pnls = np.array([t[1] for t in trades_sorted], dtype=float)
    n = len(pnls)
    wins = int(np.sum(pnls > 0.5))
    bes = int(np.sum(np.abs(pnls) <= 0.5))
    losses = int(np.sum(pnls < -0.5))
    wr = wins / n * 100.0
    total_pnl = float(np.sum(pnls))
    ev = total_pnl / (n * STAKE)

    eq = np.cumsum(pnls)
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(pk - eq)) if n else 0.0
    calmar = (total_pnl / max_dd) if max_dd > 0 else 0.0

    by_month: Dict[str, float] = defaultdict(float)
    for ep, p in trades_sorted:
        ym = datetime.fromtimestamp(ep, tz=timezone.utc).strftime("%Y-%m")
        by_month[ym] += p

    months_total = len(by_month)
    months_pos = sum(1 for v in by_month.values() if v > 0)

    if ev >= 0.03 and months_pos >= int(months_total * 0.55) and n >= 150:
        verdict = "APROBADA 365D"
    elif ev > 0.01:
        verdict = "POSITIVA LEVE"
    elif ev > -0.02:
        verdict = "NEUTRAL (SIN EDGE)"
    else:
        verdict = "NO PASÓ (NEGATIVA)"

    return {
        "n": n,
        "wbl": f"{wins}/{bes}/{losses}",
        "wr": round(wr, 2),
        "ev": round(ev, 4),
        "pnl": round(total_pnl, 2),
        "dd": round(max_dd, 2),
        "calmar": round(calmar, 2),
        "months_str": f"{months_pos} / {months_total}",
        "by_month": by_month,
        "verdict": verdict,
    }


async def run_mult_365():
    logger.info("Iniciando Validación de Fuego 365 Días (Multipliers Deriv, velas 15m)...")
    req_counter = [0]
    market_data = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym, group in MARKET_GROUPS:
            cal, status = await calibrate_multiplier(ws, sym, req_counter)
            if not cal:
                logger.warning("%s (%s): %s", sym, group, status)
                continue
            candles = await fetch_candles_15m_long(ws, sym, DAYS_365, req_counter)
            if len(candles) < 1000:
                logger.warning("%s: solo %d velas, omitido", sym, len(candles))
                continue
            logger.info(
                "%s (%s) | x%d | Comm=$%.3f (%.2f%%) | %d velas 15m (~%dd)",
                sym, group, cal["multiplier"], cal["commission"], cal["comm_pct_stake"],
                len(candles), int((int(candles[-1]["epoch"]) - int(candles[0]["epoch"])) / 86400),
            )
            epochs = np.array([int(cd["epoch"]) for cd in candles], dtype=np.int64)
            o = np.array([float(cd["open"]) for cd in candles], dtype=float)
            h = np.array([float(cd["high"]) for cd in candles], dtype=float)
            l = np.array([float(cd["low"]) for cd in candles], dtype=float)
            c = np.array([float(cd["close"]) for cd in candles], dtype=float)
            ind = compute_indicators(epochs, o, h, l, c)
            market_data.append((sym, group, cal, epochs, o, h, l, c, ind))

    # Evaluaciones a correr sobre 365 días completos
    tests = [
        ("Sintéticos", "4. BB/Keltner Squeeze 15m", strat_4_squeeze_breakout, "2:1 + BE (+$20/-$10)", 20.0, 10.0, True),
        ("Sintéticos", "4. BB/Keltner Squeeze 15m", strat_4_squeeze_breakout, "1:1 (+$10/-$10)", 10.0, 10.0, False),
        ("Sintéticos", "6. [Control] Aleatorio", strat_6_baseline_aleatorio, "2:1 + BE (+$20/-$10)", 20.0, 10.0, True),
        ("Forex/Oro", "1. MTF (1h+15m) + MACD + ADX", strat_1_mtf_macd_adx, "1.5:1 (+$15/-$10)", 15.0, 10.0, False),
        ("Forex/Oro", "1. MTF (1h+15m) + MACD + ADX", strat_1_mtf_macd_adx, "2:1 + BE (+$20/-$10)", 20.0, 10.0, True),
        ("Forex/Oro", "6. [Control] Aleatorio", strat_6_baseline_aleatorio, "1.5:1 (+$15/-$10)", 15.0, 10.0, False),
    ]

    summary_rows = []
    per_market_rows = []
    monthly_series: Dict[str, Dict[str, float]] = {}

    for group, s_name, s_fn, p_label, tp_u, sl_u, use_be in tests:
        all_trades: List[Tuple[int, float]] = []
        for sym, grp, cal, epochs, o, h, l, c, ind in market_data:
            if grp != group:
                continue
            sigs = s_fn(o, h, l, c, ind)
            tr = eval_with_timestamps(
                sigs, epochs, h, l, c, cal["multiplier"], cal["commission"], tp_u, sl_u, trailing_be=use_be
            )
            all_trades.extend(tr)

            # Desglose por mercado solo para los 2 finalistas principales
            is_star = (
                (group == "Sintéticos" and s_name.startswith("4.") and p_label.startswith("2:1"))
                or (group == "Forex/Oro" and s_name.startswith("1.") and p_label.startswith("1.5:1"))
            )
            if is_star and tr:
                ms = summarize_365(tr)
                per_market_rows.append([
                    group, sym, f"x{cal['multiplier']} ({cal['comm_pct_stake']:.1f}%)",
                    s_name, p_label, ms["n"], ms["wbl"], ms["wr"], ms["ev"],
                    ms["pnl"], ms["dd"], ms["months_str"],
                ])

        st = summarize_365(all_trades)
        if not st:
            continue
        summary_rows.append([
            group, s_name, p_label, st["n"], st["wbl"], st["wr"], st["ev"],
            st["pnl"], st["dd"], st["calmar"], st["months_str"], st["verdict"],
        ])

        if not s_name.startswith("6."):
            col_key = f"{group} | {s_name[:12]} | {p_label.split()[0]}"
            monthly_series[col_key] = st["by_month"]

    # Construir tabla Mes a Mes
    all_months = sorted({m for d in monthly_series.values() for m in d.keys()})
    series_keys = list(monthly_series.keys())
    monthly_headers = ["Mes (UTC)"] + series_keys
    monthly_rows = []
    for ym in all_months:
        row = [ym] + [round(monthly_series[k].get(ym, 0.0), 2) for k in series_keys]
        monthly_rows.append(row)

    logger.info("Subiendo resultados de Validación 365d a Google Sheets...")
    push_tab(
        "Validación 365d (Resumen)",
        [
            "Grupo", "Estrategia (15m)", "Perfil SL/TP", "Trades 365d",
            "W/BE/L", "% Acierto", "EV ($/$1)", "P&L 365d ($10 fijo)",
            "DD Máx 365d ($)", "Calmar 365d", "Meses Verdes", "Veredicto 365d",
        ],
        summary_rows,
    )
    push_tab(
        "365d Por Mercado",
        [
            "Grupo", "Mercado", "Mult (Comm)", "Estrategia", "Perfil",
            "Trades", "W/BE/L", "% Acierto", "EV ($/$1)", "P&L 365d ($)",
            "DD Máx ($)", "Meses Verdes",
        ],
        per_market_rows,
    )
    push_tab("365d Mes a Mes", monthly_headers, monthly_rows)
    logger.info("¡Validación 365 días completada!")


if __name__ == "__main__":
    asyncio.run(run_mult_365())
