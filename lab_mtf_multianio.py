import asyncio
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import websockets

from lab_contexto import (
    DERIV_WS_URL,
    SYMBOLS,
    CCS_TZ,
    adx_series,
    ema,
    macd_series,
    build_htf_trend_5m,
    s7_mtf_macd_adx,
    calibrate_live_barrier_pct,
    push_tab,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("lab_mtf_multianio")

DAYS_HISTORY = int(os.getenv("DAYS_HISTORY", "730"))  # 730 = 2 años, 1095 = 3 años
TARGET_PAYOUT = max(1.55, float(os.getenv("TARGET_PAYOUT", "1.60")))
RIESGO_DIARIO = 50.0
META_DIARIA = 50.0
MIN_STAKE = 0.35
LADDER_WEIGHTS = [0.2330, 0.1456, 0.2366, 0.3848]
TRAILING_LEVELS = [(0.60, 0.00), (0.80, 0.50), (1.00, 0.75)]


def session_date_ccs(epoch: int) -> Tuple[str, int]:
    """Devuelve (fecha_sesion_7AM_a_6AM, hora_ccs)."""
    dt_ccs = datetime.fromtimestamp(epoch, tz=CCS_TZ)
    shifted = dt_ccs - timedelta(hours=6)
    return shifted.strftime("%Y-%m-%d"), dt_ccs.hour


async def ws_send_recv(ws, payload: dict, req_counter: List[int], timeout: float = 20.0) -> dict:
    req_counter[0] += 1
    req_id = req_counter[0]
    p = dict(payload)
    p["req_id"] = req_id
    await ws.send(json.dumps(p))
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
        msg = json.loads(raw)
        if msg.get("req_id") == req_id:
            return msg


async def fetch_candles_1m_long(symbol: str, days: int, req_counter: List[int]) -> List[dict]:
    """
    Descarga hasta `days` días de velas de 1m en bloques de 5,000 con reconexión automática.
    """
    now_ep = int(time.time())
    start_ep = now_ep - days * 86400
    end_ep = now_ep
    all_candles: Dict[int, dict] = {}
    max_chunks = (days * 1440) // 4800 + 20

    ws = await websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20)
    try:
        for chunk_i in range(max_chunks):
            resp = None
            for attempt in range(3):
                try:
                    resp = await ws_send_recv(
                        ws,
                        {
                            "ticks_history": symbol,
                            "end": str(end_ep),
                            "count": 5000,
                            "style": "candles",
                            "granularity": 60,
                        },
                        req_counter,
                        timeout=25.0,
                    )
                    break
                except Exception as exc:
                    logger.warning("%s chunk %d intento %d falló (%r). Reconectando...", symbol, chunk_i, attempt + 1, exc)
                    try:
                        await ws.close()
                    except Exception:
                        pass
                    await asyncio.sleep(2.0)
                    ws = await websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20)

            if resp is None or "error" in resp:
                err = resp["error"].get("message") if resp and "error" in resp else "sin respuesta"
                if "rate limit" in err.lower():
                    logger.warning("%s rate limit en chunk %d; esperando 20s y reintentando...", symbol, chunk_i)
                    await asyncio.sleep(20.0)
                    # Reintentar este mismo end_ep en la siguiente iteración
                    resp_retry = None
                    for retry_i in range(4):
                        try:
                            resp_retry = await ws_send_recv(
                                ws,
                                {
                                    "ticks_history": symbol,
                                    "end": str(end_ep),
                                    "count": 5000,
                                    "style": "candles",
                                    "granularity": 60,
                                },
                                req_counter,
                                timeout=25.0,
                            )
                        except Exception:
                            resp_retry = None
                        if resp_retry and "error" not in resp_retry:
                            resp = resp_retry
                            break
                        wait_s = 25.0 * (retry_i + 1)
                        logger.warning("%s aún en rate limit; esperando %.0fs...", symbol, wait_s)
                        await asyncio.sleep(wait_s)
                    if resp is None or "error" in resp:
                        logger.warning("%s no se recuperó del rate limit en chunk %d; usando velas descargadas.", symbol, chunk_i)
                        break
                else:
                    logger.warning("%s fin de historial o error en chunk %d: %s", symbol, chunk_i, err)
                    break

            candles = resp.get("candles", [])
            if not candles:
                break

            for cd in candles:
                all_candles[int(cd["epoch"])] = cd

            oldest = int(candles[0]["epoch"])
            if oldest <= start_ep or len(candles) < 100 or oldest >= end_ep:
                break

            end_ep = oldest - 60
            if (chunk_i + 1) % 30 == 0:
                dt_old = datetime.fromtimestamp(oldest, tz=CCS_TZ).strftime("%Y-%m-%d")
                logger.info("  %s progreso: %d velas (hasta %s)", symbol, len(all_candles), dt_old)
            await asyncio.sleep(0.85)
    finally:
        try:
            await ws.close()
        except Exception:
            pass

    return [all_candles[k] for k in sorted(all_candles.keys()) if k >= start_ep]


def update_trailing_floor(pnl_daily: float, stop_floor: float, trailing_active: bool, daily_target: float) -> Tuple[float, bool]:
    for trigger_ratio, floor_ratio in TRAILING_LEVELS:
        if pnl_daily >= daily_target * trigger_ratio:
            new_floor = round(daily_target * floor_ratio, 2)
            if new_floor > stop_floor:
                stop_floor = new_floor
                trailing_active = True

    if pnl_daily > daily_target:
        step_size = daily_target * 0.50
        extra_steps = int((pnl_daily - daily_target) // step_size)
        if extra_steps >= 1:
            dynamic_floor = round(daily_target * (0.75 + extra_steps * 0.40), 2)
            if dynamic_floor > stop_floor:
                stop_floor = dynamic_floor
                trailing_active = True
    return stop_floor, trailing_active


def simulate_multianio(stream: List[Tuple[int, str, bool, float]], daily_risk: float = RIESGO_DIARIO) -> Tuple[dict, List[list], List[list]]:
    """
    Replica exactamente RiskManager + jornada 7:00 AM -> 6:00 AM CCS del bot en vivo.
    """
    daily_target = daily_risk
    by_day: Dict[str, List[Tuple[int, str, bool, float]]] = defaultdict(list)
    for ep, sym, won, ratio in stream:
        day_str, hr_ccs = session_date_ccs(ep)
        # Respetar corte forzoso de las 6:00 AM CCS (6:00-6:59 no se opera)
        if hr_ccs == 6:
            continue
        by_day[day_str].append((ep, sym, won, ratio))

    days = sorted(by_day.keys())
    if not days:
        return {}, [], []

    daily_rows: List[list] = []
    monthly_stats: Dict[str, List[float]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0.0])
    # [days, trades, wins, green_days, be_days, red_days, pnl]

    cum_pnl = 0.0
    equity_peak = 0.0
    max_dd = 0.0
    cur_red_streak = 0
    max_red_streak = 0
    total_trades = 0
    total_wins = 0
    green_days = 0
    be_days = 0
    red_days = 0
    best_day = -1e9
    worst_day = 1e9

    for day in days:
        trades = by_day[day]
        pnl_daily = 0.0
        peak_day = 0.0
        attempt = 1
        stop_floor = -daily_risk
        trailing_active = False
        d_trades = 0
        d_wins = 0
        reason = "FIN_JORNADA_6AM"

        for _, _, won, r in trades:
            if attempt > len(LADDER_WEIGHTS):
                reason = "TRAILING_STOP_ALCANZADO" if trailing_active else "ESCALERA_4_INTENTOS_AGOTADA"
                break

            remaining_buffer = pnl_daily - stop_floor
            if remaining_buffer < MIN_STAKE:
                reason = "TRAILING_STOP_ALCANZADO" if trailing_active else "STOP_DIARIO_ALCANZADO"
                break

            ladder_stake = daily_risk * LADDER_WEIGHTS[attempt - 1]
            stake = round(min(ladder_stake, max(0.0, remaining_buffer)), 2)
            if stake < MIN_STAKE:
                reason = "TRAILING_STOP_ALCANZADO" if trailing_active else "STOP_DIARIO_ALCANZADO"
                break

            d_trades += 1
            total_trades += 1
            if won:
                pnl_trade = round(stake * r, 2)
                d_wins += 1
                total_wins += 1
                pnl_daily = round(pnl_daily + pnl_trade, 2)
                attempt = 1
            else:
                pnl_trade = round(-stake, 2)
                pnl_daily = round(pnl_daily + pnl_trade, 2)
                attempt += 1

            if pnl_daily > peak_day:
                peak_day = pnl_daily

            stop_floor, trailing_active = update_trailing_floor(pnl_daily, stop_floor, trailing_active, daily_target)

            if (pnl_daily - stop_floor) < MIN_STAKE:
                reason = "TRAILING_STOP_ALCANZADO" if trailing_active else "STOP_DIARIO_ALCANZADO"
                break
            if attempt > len(LADDER_WEIGHTS):
                reason = "TRAILING_STOP_ALCANZADO" if trailing_active else "ESCALERA_4_INTENTOS_AGOTADA"
                break

        cum_pnl = round(cum_pnl + pnl_daily, 2)
        if cum_pnl > equity_peak:
            equity_peak = cum_pnl
        dd = round(equity_peak - cum_pnl, 2)
        if dd > max_dd:
            max_dd = dd

        if pnl_daily > daily_risk * 0.02:
            green_days += 1
            cur_red_streak = 0
            g_flag, be_flag, r_flag = 1, 0, 0
        elif pnl_daily < -daily_risk * 0.02:
            red_days += 1
            cur_red_streak += 1
            max_red_streak = max(max_red_streak, cur_red_streak)
            g_flag, be_flag, r_flag = 0, 0, 1
        else:
            be_days += 1
            cur_red_streak = 0
            g_flag, be_flag, r_flag = 0, 1, 0

        best_day = max(best_day, pnl_daily)
        worst_day = min(worst_day, pnl_daily)

        ym = day[:7]
        ms = monthly_stats[ym]
        ms[0] += 1
        ms[1] += d_trades
        ms[2] += d_wins
        ms[3] += g_flag
        ms[4] += be_flag
        ms[5] += r_flag
        ms[6] = round(ms[6] + pnl_daily, 2)

        daily_rows.append([
            day, d_trades, d_wins, d_trades - d_wins, round(peak_day, 2), round(pnl_daily, 2), reason, cum_pnl
        ])

    monthly_rows: List[list] = []
    m_cum = 0.0
    m_peak = 0.0
    for ym in sorted(monthly_stats.keys()):
        d_cnt, tr_cnt, w_cnt, g_d, b_d, r_d, m_pnl = monthly_stats[ym]
        m_cum = round(m_cum + m_pnl, 2)
        m_peak = max(m_peak, m_cum)
        wr = round((w_cnt / tr_cnt) * 100.0, 2) if tr_cnt > 0 else 0.0
        monthly_rows.append([
            ym, int(d_cnt), int(tr_cnt), wr, int(g_d), int(b_d), int(r_d),
            round(m_pnl, 2), round(m_pnl * 0.10, 2), m_cum, round(m_peak - m_cum, 2),
        ])

    n_months = max(1, len(monthly_rows))
    summary = {
        "periodo": f"{days[0]} a {days[-1]}",
        "dias": len(days),
        "meses": len(monthly_rows),
        "trades": total_trades,
        "wins": total_wins,
        "wr_pct": round((total_wins / total_trades) * 100.0, 2) if total_trades > 0 else 0.0,
        "green_days": green_days,
        "be_days": be_days,
        "red_days": red_days,
        "pnl_50": round(cum_pnl, 2),
        "pnl_5": round(cum_pnl * 0.10, 2),
        "avg_month_50": round(cum_pnl / n_months, 2),
        "avg_month_5": round((cum_pnl * 0.10) / n_months, 2),
        "max_dd_50": round(max_dd, 2),
        "max_dd_5": round(max_dd * 0.10, 2),
        "max_red_streak": max_red_streak,
        "best_day_50": round(best_day, 2),
        "worst_day_50": round(worst_day, 2),
        "positive_months": sum(1 for r in monthly_rows if r[7] > 0),
    }
    return summary, monthly_rows, daily_rows


async def run_multianio():
    t0 = time.time()
    logger.info(
        "Iniciando Backtest Multi-Año MTF (5m+1m MACD+ADX) | Días objetivo: %d | Pago objetivo: %.2f:1",
        DAYS_HISTORY, TARGET_PAYOUT,
    )
    req_counter = [0]
    raw_events: List[Tuple[int, str, bool, float]] = []
    cal_rows: List[list] = []

    for sym in SYMBOLS:
        async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws_cal:
            cal = await calibrate_live_barrier_pct(ws_cal, sym, TARGET_PAYOUT, req_counter)
        if not cal:
            logger.warning("No se pudo calibrar %s; omitiendo", sym)
            continue
        barrier_pct, actual_ratio = cal

        candles = await fetch_candles_1m_long(sym, DAYS_HISTORY, req_counter)
        if len(candles) < 500:
            logger.warning("%s muy pocas velas (%d); omitiendo", sym, len(candles))
            continue

        epochs = np.array([int(c["epoch"]) for c in candles], dtype=np.int64)
        opens = np.array([float(c["open"]) for c in candles], dtype=float)
        highs = np.array([float(c["high"]) for c in candles], dtype=float)
        lows = np.array([float(c["low"]) for c in candles], dtype=float)
        closes = np.array([float(c["close"]) for c in candles], dtype=float)

        d_ini = datetime.fromtimestamp(int(epochs[0]), tz=CCS_TZ).strftime("%Y-%m-%d")
        d_fin = datetime.fromtimestamp(int(epochs[-1]), tz=CCS_TZ).strftime("%Y-%m-%d")

        m_line, m_sig, m_hist = macd_series(closes)
        ind = {
            "adx14": adx_series(highs, lows, closes, 14),
            "ema20": ema(closes, 20),
            "macd_line": m_line,
            "macd_sig": m_sig,
            "macd_hist": m_hist,
            "trend5m": build_htf_trend_5m(epochs, closes),
        }

        sigs = s7_mtf_macd_adx(opens, highs, lows, closes, ind)
        last_exit = -1
        sym_w = 0
        sym_l = 0
        for idx, direction in sigs:
            if idx <= last_exit or idx + 2 >= len(closes):
                continue
            entry = closes[idx]
            dist = entry * barrier_pct
            if direction == "UP":
                won = bool((highs[idx + 1] >= entry + dist) or (highs[idx + 2] >= entry + dist))
            else:
                won = bool((lows[idx + 1] <= entry - dist) or (lows[idx + 2] <= entry - dist))
            raw_events.append((int(epochs[idx]), sym, won, actual_ratio))
            if won:
                sym_w += 1
            else:
                sym_l += 1
            last_exit = idx + 2

        tot_s = sym_w + sym_l
        wr_s = round((sym_w / tot_s) * 100.0, 2) if tot_s > 0 else 0.0
        logger.info(
            "%s | %s -> %s (%d velas) | Barrera %.4f%% (%.2fx) | Señales: %d | WR: %.2f%%",
            sym, d_ini, d_fin, len(candles), barrier_pct * 100, actual_ratio, tot_s, wr_s,
        )
        cal_rows.append([sym, d_ini, d_fin, len(candles), round(barrier_pct * 100, 4), round(actual_ratio, 2), tot_s, wr_s])

    # Unificar cronológicamente (máx 1 operación abierta a la vez = 120s)
    raw_events.sort(key=lambda x: x[0])
    stream: List[Tuple[int, str, bool, float]] = []
    busy_until = -1
    for ep, sym, won, ratio in raw_events:
        if ep < busy_until:
            continue
        stream.append((ep, sym, won, ratio))
        busy_until = ep + 120

    summary, monthly_rows, daily_rows = simulate_multianio(stream, RIESGO_DIARIO)
    if not summary:
        logger.error("No se generaron días simulados.")
        return

    elapsed = (time.time() - t0) / 60.0
    logger.info("============================================================")
    logger.info("RESUMEN MULTI-AÑO MTF | %s (%d días / %d meses) | Tiempo: %.1f min",
                summary["periodo"], summary["dias"], summary["meses"], elapsed)
    logger.info("Trades: %d | Ganadas: %d | Acierto: %.2f%%",
                summary["trades"], summary["wins"], summary["wr_pct"])
    logger.info("Días Verdes: %d | Días $0 (BE): %d | Días Rojos: %d | Peor racha rojos: %d días",
                summary["green_days"], summary["be_days"], summary["red_days"], summary["max_red_streak"])
    logger.info("Meses positivos: %d/%d", summary["positive_months"], summary["meses"])
    logger.info("P&L Total ($50/día): %+.2f USD | Prom/mes: %+.2f USD | Max DD: -%.2f USD",
                summary["pnl_50"], summary["avg_month_50"], summary["max_dd_50"])
    logger.info("P&L Total ($5/día):  %+.2f USD | Prom/mes: %+.2f USD | Max DD: -%.2f USD",
                summary["pnl_5"], summary["avg_month_5"], summary["max_dd_5"])
    logger.info("Mejor día ($50): %+.2f USD | Peor día ($50): %+.2f USD",
                summary["best_day_50"], summary["worst_day_50"])
    logger.info("============================================================")

    summary_rows = [
        ["Período analizado", summary["periodo"], ""],
        ["Días / Meses simulados", f"{summary['dias']} días", f"{summary['meses']} meses ({summary['positive_months']} positivos)"],
        ["Operaciones tomadas", summary["trades"], f"{summary['wr_pct']}% acierto"],
        ["Días Verdes / $0 BE / Rojos", f"{summary['green_days']} / {summary['be_days']} / {summary['red_days']}", f"Peor racha roja: {summary['max_red_streak']} días"],
        ["P&L Total Neto", f"{summary['pnl_50']:+.2f} USD (con $50/día)", f"{summary['pnl_5']:+.2f} USD (con $5/día)"],
        ["Promedio Mensual", f"{summary['avg_month_50']:+.2f} USD/mes ($50)", f"{summary['avg_month_5']:+.2f} USD/mes ($5)"],
        ["Drawdown Máximo", f"-{summary['max_dd_50']:.2f} USD ($50)", f"-{summary['max_dd_5']:.2f} USD ($5)"],
        ["Mejor Día / Peor Día ($50)", f"{summary['best_day_50']:+.2f} USD", f"{summary['worst_day_50']:+.2f} USD"],
    ]

    push_tab("MTF Multi-Año Resumen", ["Métrica", "Valor Principal", "Detalle / Escala $5"], summary_rows)
    push_tab(
        "MTF Multi-Año Mensual",
        ["Mes", "Días", "Ops", "% Acierto", "Días +", "Días $0", "Días -", "P&L Mes ($50)", "P&L Mes ($5)", "Acumulado ($50)", "DD ($50)"],
        monthly_rows,
    )
    push_tab(
        "MTF Multi-Año Mercados",
        ["Mercado", "Desde", "Hasta", "Velas 1m", "Barrera (%)", "Pago Real (x)", "Señales", "% Acierto"],
        cal_rows,
    )
    push_tab(
        "MTF Multi-Año Diario (Últ. 400)",
        ["Fecha Sesión", "Ops", "Ganadas", "Perdidas", "Pico Día ($50)", "P&L Final ($50)", "Motivo Cierre", "Acumulado ($50)"],
        daily_rows[-400:],
    )


if __name__ == "__main__":
    asyncio.run(run_multianio())
