import asyncio
import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import websockets

from lab_contexto import (
    DERIV_WS_URL,
    ema,
    sma,
    rsi_series,
    atr_series,
    adx_series,
    macd_series,
    rolling_max_prev,
    rolling_min_prev,
    push_tab,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deriv_lab_multipliers")

# Mercados a evaluar: Forex/Oro real vs Sintéticos
MARKET_GROUPS: List[Tuple[str, str]] = [
    ("frxXAUUSD", "Forex/Oro"),
    ("frxEURUSD", "Forex/Oro"),
    ("frxGBPUSD", "Forex/Oro"),
    ("frxUSDJPY", "Forex/Oro"),
    ("R_75", "Sintéticos"),
    ("R_100", "Sintéticos"),
    ("1HZ75V", "Sintéticos"),
    ("1HZ100V", "Sintéticos"),
]

GRANULARITY = 900  # Velas de 15 minutos
DAYS_MULT = 90     # 90 días de historia real (~8,640 velas de 15m por símbolo)
STAKE = 10.0
MC_MONTHS = 1000
MC_SEED = 42


async def ws_req(ws, payload: dict, req_counter: List[int]) -> dict:
    req_counter[0] += 1
    rid = req_counter[0]
    body = dict(payload)
    body["req_id"] = rid
    await ws.send(json.dumps(body))
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=25)
        data = json.loads(raw)
        if data.get("req_id") == rid:
            if "error" in data:
                # Reset de errores consecutivos en Deriv WS (evita 1008 policy violation)
                try:
                    req_counter[0] += 1
                    prid = req_counter[0]
                    await ws.send(json.dumps({"ping": 1, "req_id": prid}))
                    while True:
                        praw = await asyncio.wait_for(ws.recv(), timeout=10)
                        if json.loads(praw).get("req_id") == prid:
                            break
                except Exception:
                    pass
            return data


async def calibrate_multiplier(
    ws, symbol: str, req_counter: List[int]
) -> Tuple[Optional[dict], str]:
    """
    Consulta contracts_for (limpio) + proposal real en Deriv para obtener:
    - rango oficial de multiplicadores permitidos (con fallback directo a proposal)
    - comisión exacta en USD sobre stake=$10 para un multiplicador bajo/medio sano
    """
    mult_ranges: List[int] = []
    cf = await ws_req(ws, {"contracts_for": symbol}, req_counter)
    if "error" not in cf:
        avail = cf.get("contracts_for", {}).get("available", [])
        for item in avail:
            if item.get("contract_type") == "MULTUP" and item.get("multiplier_range"):
                mult_ranges.extend(item["multiplier_range"])
        mult_ranges = sorted(set(int(m) for m in mult_ranges))

    if not mult_ranges:
        # Fallback estándar oficial de Deriv si contracts_for no devuelve rango en el endpoint público
        if symbol.startswith("frx"):
            mult_ranges = [50, 100, 200, 400]
        else:
            mult_ranges = [20, 40, 50, 100, 200]

    # Elegimos un multiplicador bajo/medio sano buscando comisión <= 5% del stake
    candidates = [mult_ranges[1]] + [mult_ranges[0]] + mult_ranges[2:] if len(mult_ranges) > 1 else mult_ranges
    best = None
    last_err = ""

    for m in candidates[:5]:
        await asyncio.sleep(0.35)
        prop = await ws_req(
            ws,
            {
                "proposal": 1,
                "amount": STAKE,
                "basis": "stake",
                "contract_type": "MULTUP",
                "currency": "USD",
                "multiplier": m,
                "underlying_symbol": symbol,
            },
            req_counter,
        )
        if "error" in prop:
            last_err = prop["error"].get("message", "error")
            continue

        p = prop.get("proposal", {})
        comm = float(p.get("commission", 0.0) or 0.0)
        spot = float(p.get("spot", 0.0) or 0.0)
        if spot <= 0:
            continue

        cand = {
            "symbol": symbol,
            "multiplier": m,
            "commission": comm,
            "comm_pct_stake": (comm / STAKE) * 100.0,
            "spot": spot,
            "range_str": f"{mult_ranges[0]}x..{mult_ranges[-1]}x",
        }
        # Nunca sobrescribir un multiplicador sano con uno de comisión más alta
        if best is None or comm < best["commission"]:
            best = cand
        if comm <= STAKE * 0.05:
            best = cand
            break

    if not best:
        return None, f"Rechazado proposal: {last_err}"
    return best, "OK"


async def fetch_candles_15m(
    ws, symbol: str, days: int, req_counter: List[int]
) -> List[dict]:
    """Descarga hasta `days` días de velas de 15m en bloques de 4,500."""
    now_ep = int(time.time())
    start_ep = now_ep - days * 86400
    end_ep = now_ep
    all_candles: Dict[int, dict] = {}

    for _ in range(4):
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

    ordered = [all_candles[k] for k in sorted(all_candles.keys()) if k >= start_ep]
    return ordered


# ===========================================================================
# INDICADORES Y ESTRATEGIAS 15M (SIN VENCIMIENTO — CON SL/TP REALES)
# ===========================================================================
def build_htf_trend_1h(epochs: np.ndarray, closes: np.ndarray) -> np.ndarray:
    """Tendencia 1h (EMA 20 vs EMA 50 sobre cierres de bloque horario) sin lookahead."""
    n = len(closes)
    out = np.zeros(n, dtype=np.int8)
    h_closes = []
    h_map = []
    last_bucket = -1
    for i in range(n):
        bucket = int(epochs[i] // 3600)
        if bucket != last_bucket and i > 0:
            h_closes.append(closes[i - 1])
            h_map.append(i)
            last_bucket = bucket
        elif last_bucket == -1:
            last_bucket = bucket

    if len(h_closes) < 55:
        return out

    hc = np.array(h_closes, dtype=float)
    he20 = ema(hc, 20)
    he50 = ema(hc, 50)

    cur_dir = 0
    ptr = 0
    for i in range(n):
        while ptr < len(h_map) and h_map[ptr] <= i:
            if not np.isnan(he20[ptr]) and not np.isnan(he50[ptr]):
                cur_dir = 1 if he20[ptr] > he50[ptr] else -1
            ptr += 1
        out[i] = cur_dir
    return out


def compute_indicators(epochs, o, h, l, c) -> dict:
    e9 = ema(c, 9)
    e20 = ema(c, 20)
    e50 = ema(c, 50)
    rsi14 = rsi_series(c, 14)
    atr14 = atr_series(h, l, c, 14)
    adx14 = adx_series(h, l, c, 14)
    m_line, m_sig, m_hist = macd_series(c)
    sma20 = sma(c, 20)
    # Desviación estándar 20v para Bollinger
    std20 = np.full(len(c), np.nan)
    for i in range(19, len(c)):
        std20[i] = np.std(c[i - 19 : i + 1])
    bb_up = sma20 + 2.0 * std20
    bb_lo = sma20 - 2.0 * std20
    kc_up = e20 + 1.5 * atr14
    kc_lo = e20 - 1.5 * atr14

    return {
        "e9": e9,
        "e20": e20,
        "e50": e50,
        "rsi14": rsi14,
        "atr14": atr14,
        "adx14": adx14,
        "macd_hist": m_hist,
        "bb_up": bb_up,
        "bb_lo": bb_lo,
        "kc_up": kc_up,
        "kc_lo": kc_lo,
        "hh16": rolling_max_prev(h, 16),
        "ll16": rolling_min_prev(l, 16),
        "trend1h": build_htf_trend_1h(epochs, c),
    }


def strat_1_mtf_macd_adx(o, h, l, c, ind) -> List[Tuple[int, str]]:
    """1. MTF (1h+15m) + MACD + ADX (>22) — versión sin vencimiento de nuestra #1."""
    sigs = []
    t1h, e20, mh, adx = ind["trend1h"], ind["e20"], ind["macd_hist"], ind["adx14"]
    for i in range(60, len(c) - 2):
        if np.isnan(e20[i]) or np.isnan(mh[i]) or np.isnan(mh[i - 1]) or np.isnan(adx[i]):
            continue
        if adx[i] < 22:
            continue
        if t1h[i] == 1 and c[i] > e20[i] and mh[i] > 0 and mh[i] > mh[i - 1] and c[i] > o[i]:
            sigs.append((i, "UP"))
        elif t1h[i] == -1 and c[i] < e20[i] and mh[i] < 0 and mh[i] < mh[i - 1] and c[i] < o[i]:
            sigs.append((i, "DOWN"))
    return sigs


def strat_2_pullback_ema(o, h, l, c, ind) -> List[Tuple[int, str]]:
    """2. Pullback a EMA20 en tendencia 1h + EMA20>EMA50 + vela de rechazo."""
    sigs = []
    t1h, e20, e50, rsi = ind["trend1h"], ind["e20"], ind["e50"], ind["rsi14"]
    for i in range(60, len(c) - 2):
        if np.isnan(e50[i]) or np.isnan(rsi[i]):
            continue
        if t1h[i] == 1 and e20[i] > e50[i] and l[i] <= e20[i] and c[i] > e20[i] and c[i] > o[i] and 42 <= rsi[i] <= 65:
            sigs.append((i, "UP"))
        elif t1h[i] == -1 and e20[i] < e50[i] and h[i] >= e20[i] and c[i] < e20[i] and c[i] < o[i] and 35 <= rsi[i] <= 58:
            sigs.append((i, "DOWN"))
    return sigs


def strat_3_breakout_rango(o, h, l, c, ind) -> List[Tuple[int, str]]:
    """3. Ruptura de rango 4h (16 velas 15m) a favor de tendencia 1h + ADX > 20."""
    sigs = []
    t1h, hh, ll, adx = ind["trend1h"], ind["hh16"], ind["ll16"], ind["adx14"]
    for i in range(60, len(c) - 2):
        if np.isnan(hh[i]) or np.isnan(adx[i]):
            continue
        if adx[i] < 20:
            continue
        if t1h[i] == 1 and c[i] > hh[i] and c[i - 1] <= hh[i - 1]:
            sigs.append((i, "UP"))
        elif t1h[i] == -1 and c[i] < ll[i] and c[i - 1] >= ll[i - 1]:
            sigs.append((i, "DOWN"))
    return sigs


def strat_4_squeeze_breakout(o, h, l, c, ind) -> List[Tuple[int, str]]:
    """4. BB/Keltner Squeeze Breakout en 15m (compresión -> expansión)."""
    sigs = []
    bb_u, bb_l, kc_u, kc_l, mh = ind["bb_up"], ind["bb_lo"], ind["kc_up"], ind["kc_lo"], ind["macd_hist"]
    for i in range(60, len(c) - 2):
        if np.isnan(bb_u[i - 1]) or np.isnan(kc_u[i - 1]) or np.isnan(mh[i]):
            continue
        was_squeeze = (bb_u[i - 1] < kc_u[i - 1]) and (bb_l[i - 1] > kc_l[i - 1])
        is_release = (bb_u[i] >= kc_u[i]) or (bb_l[i] <= kc_l[i])
        if was_squeeze and is_release:
            if mh[i] > 0 and c[i] > o[i]:
                sigs.append((i, "UP"))
            elif mh[i] < 0 and c[i] < o[i]:
                sigs.append((i, "DOWN"))
    return sigs


def strat_5_reversion_extremos(o, h, l, c, ind) -> List[Tuple[int, str]]:
    """5. Reversión a la media (RSI extremo <28/>72 + toque banda Bollinger + vela giro)."""
    sigs = []
    rsi, bb_u, bb_l = ind["rsi14"], ind["bb_up"], ind["bb_lo"]
    for i in range(60, len(c) - 2):
        if np.isnan(rsi[i]) or np.isnan(bb_u[i]):
            continue
        if rsi[i - 1] < 28 and l[i - 1] <= bb_l[i - 1] and c[i] > o[i] and c[i] > c[i - 1]:
            sigs.append((i, "UP"))
        elif rsi[i - 1] > 72 and h[i - 1] >= bb_u[i - 1] and c[i] < o[i] and c[i] < c[i - 1]:
            sigs.append((i, "DOWN"))
    return sigs


def strat_6_baseline_aleatorio(o, h, l, c, ind) -> List[Tuple[int, str]]:
    """6. [Baseline] Aleatorio determinístico cada 16 velas (4h) — control de comisiones."""
    sigs = []
    for i in range(60, len(c) - 2, 16):
        d = "UP" if (i // 16) % 2 == 0 else "DOWN"
        sigs.append((i, d))
    return sigs


STRATEGIES = [
    ("1. MTF (1h+15m) + MACD + ADX", strat_1_mtf_macd_adx),
    ("2. Pullback EMA20 + Tendencia 1h", strat_2_pullback_ema),
    ("3. Ruptura Rango 4h + Tendencia 1h", strat_3_breakout_rango),
    ("4. BB/Keltner Squeeze Breakout 15m", strat_4_squeeze_breakout),
    ("5. Reversión Extremos (RSI + BB)", strat_5_reversion_extremos),
    ("6. [Baseline] Aleatorio (Control)", strat_6_baseline_aleatorio),
]


def simulate_multiplier_trade(
    idx: int,
    direction: str,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    mult: int,
    comm: float,
    tp_usd: float,
    sl_usd: float,
    trailing_be: bool = False,
) -> Tuple[Optional[float], int]:
    """
    Simula un trade real de Deriv Multiplier (sin vencimiento) sobre velas 15m.
    Conservador: si en una misma vela tocan SL y TP, cuenta como pérdida (SL primero).
    Retorna (pnl_usd, exit_idx). Si no cierra antes del final de los datos, retorna (None, n-1).
    """
    n = len(c)
    entry = c[idx]
    # PnL(P) = STAKE * mult * ((P - entry)/entry) - comm  (para UP)
    # TP -> PnL = +tp_usd  => delta_pct = (tp_usd + comm) / (STAKE * mult)
    # SL -> PnL = -sl_usd  => delta_pct = (sl_usd - comm) / (STAKE * mult)
    tp_pct = (tp_usd + comm) / (STAKE * mult)
    sl_pct = max(0.00001, (sl_usd - comm) / (STAKE * mult))
    be_trigger_pct = (STAKE + comm) / (STAKE * mult)  # +$10 (1R)
    be_floor_pct = comm / (STAKE * mult)              # $0 neto (cubre comisión)

    if direction == "UP":
        tp_price = entry * (1.0 + tp_pct)
        sl_price = entry * (1.0 - sl_pct)
        be_trig = entry * (1.0 + be_trigger_pct)
        be_sl = entry * (1.0 + be_floor_pct)
    else:
        tp_price = entry * (1.0 - tp_pct)
        sl_price = entry * (1.0 + sl_pct)
        be_trig = entry * (1.0 - be_trigger_pct)
        be_sl = entry * (1.0 - be_floor_pct)

    be_active = False
    for j in range(idx + 1, n):
        hi, lo = h[j], l[j]
        if direction == "UP":
            hit_sl = lo <= sl_price
            hit_tp = hi >= tp_price
            if hit_sl:
                return (0.0 if be_active else -sl_usd), j
            if hit_tp:
                return tp_usd, j
            if trailing_be and not be_active and hi >= be_trig:
                be_active = True
                sl_price = be_sl
        else:
            hit_sl = hi >= sl_price
            hit_tp = lo <= tp_price
            if hit_sl:
                return (0.0 if be_active else -sl_usd), j
            if hit_tp:
                return tp_usd, j
            if trailing_be and not be_active and lo <= be_trig:
                be_active = True
                sl_price = be_sl

    return None, n - 1


def eval_strategy_on_symbol(
    sigs: List[Tuple[int, str]],
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    mult: int,
    comm: float,
    tp_usd: float,
    sl_usd: float,
    trailing_be: bool = False,
) -> List[float]:
    """Ejecuta 1 trade a la vez por símbolo (sin solapamiento)."""
    pnls = []
    busy_until = -1
    for idx, d in sigs:
        if idx <= busy_until:
            continue
        res, exit_idx = simulate_multiplier_trade(
            idx, d, h, l, c, mult, comm, tp_usd, sl_usd, trailing_be=trailing_be
        )
        if res is not None:
            pnls.append(res)
            busy_until = exit_idx
    return pnls


def run_mc_trades(pnls: List[float], days_span: int) -> dict:
    """Monte Carlo de 1,000 meses (30 días) sobre el pool real de trades."""
    arr = np.array(pnls, dtype=np.float64)
    trades_per_month = max(5, int(round(len(arr) * (30.0 / max(1, days_span)))))
    rng = np.random.default_rng(MC_SEED)
    monthly_pnls = np.empty(MC_MONTHS, dtype=np.float64)
    monthly_dds = np.empty(MC_MONTHS, dtype=np.float64)

    for m in range(MC_MONTHS):
        sample = rng.choice(arr, size=trades_per_month, replace=True)
        monthly_pnls[m] = float(np.sum(sample))
        eq = np.cumsum(sample)
        pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
        monthly_dds[m] = float(np.max(pk - eq))

    avg_m = float(np.mean(monthly_pnls))
    pct_pos = float(np.mean(monthly_pnls > 0.0) * 100.0)
    avg_dd = float(np.mean(monthly_dds))
    p95_dd = float(np.percentile(monthly_dds, 95))
    calmar = avg_m / avg_dd if avg_dd > 0 else 0.0
    return {
        "trades_mes": trades_per_month,
        "mc_pnl_mes": round(avg_m, 2),
        "mc_pct_pos": round(pct_pos, 1),
        "mc_dd_prom": round(avg_dd, 2),
        "mc_dd_p95": round(p95_dd, 2),
        "mc_calmar": round(calmar, 2),
    }


async def run_lab_multipliers():
    logger.info("Iniciando Laboratorio Deriv Multipliers (90 días, velas 15m, comisiones reales en vivo)...")
    req_counter = [0]
    cal_rows = []
    market_data = []

    async with websockets.connect(DERIV_WS_URL, ping_interval=25, ping_timeout=20) as ws:
        for sym, group in MARKET_GROUPS:
            cal, status = await calibrate_multiplier(ws, sym, req_counter)
            if not cal:
                logger.warning("%s (%s): %s", sym, group, status)
                cal_rows.append([sym, group, "-", "-", "-", "-", "-", status])
                continue

            candles = await fetch_candles_15m(ws, sym, DAYS_MULT, req_counter)
            if len(candles) < 300:
                cal_rows.append([sym, group, cal["multiplier"], round(cal["commission"], 3),
                                 round(cal["comm_pct_stake"], 2), "-", len(candles), "Pocas velas"])
                continue

            tp_move_pct = ((STAKE + cal["commission"]) / (STAKE * cal["multiplier"])) * 100.0
            cal_rows.append([
                sym,
                group,
                f"x{cal['multiplier']} ({cal['range_str']})",
                round(cal["commission"], 3),
                f"{cal['comm_pct_stake']:.2f}%",
                f"{tp_move_pct:.3f}%",
                len(candles),
                "OK",
            ])
            logger.info(
                "%s (%s) | x%d | Comm=$%.3f (%.2f%%) | TP 1:1=%.3f%% | %d velas 15m",
                sym, group, cal["multiplier"], cal["commission"], cal["comm_pct_stake"], tp_move_pct, len(candles)
            )

            epochs = np.array([int(cd["epoch"]) for cd in candles], dtype=np.int64)
            o = np.array([float(cd["open"]) for cd in candles], dtype=float)
            h = np.array([float(cd["high"]) for cd in candles], dtype=float)
            l = np.array([float(cd["low"]) for cd in candles], dtype=float)
            c = np.array([float(cd["close"]) for cd in candles], dtype=float)
            ind = compute_indicators(epochs, o, h, l, c)
            market_data.append((sym, group, cal, o, h, l, c, ind))

    # Evaluar 3 perfiles de salida:
    # A) 1:1 Exacto (+$10 / -$10)
    # B) 1.5:1 (+$15 / -$10)
    # C) 2:1 con Break-Even al tocar +$10 (+$20 / -$10, BE en +$10)
    exit_modes = [
        ("1:1 (+$10/-$10)", 10.0, 10.0, False, 50.0),
        ("1.5:1 (+$15/-$10)", 15.0, 10.0, False, 40.0),
        ("2:1 + BE (+$20/-$10)", 20.0, 10.0, True, 33.3),
    ]

    ranking_rows = []
    mc_candidates = []

    groups_present = sorted(set(m[1] for m in market_data))
    for group in groups_present:
        g_markets = [m for m in market_data if m[1] == group]
        for strat_name, strat_fn in STRATEGIES:
            # Precalcular señales por mercado
            sigs_by_sym = [(m, strat_fn(m[3], m[4], m[5], m[6], m[7])) for m in g_markets]
            for mode_label, tp_u, sl_u, use_be, eq_wr in exit_modes:
                all_pnls: List[float] = []
                for m, sigs in sigs_by_sym:
                    _sym, _grp, cal, _o, h, l, c, _ind = m
                    all_pnls.extend(
                        eval_strategy_on_symbol(
                            sigs, h, l, c, cal["multiplier"], cal["commission"], tp_u, sl_u, trailing_be=use_be
                        )
                    )
                if len(all_pnls) < 20:
                    continue

                arr = np.array(all_pnls, dtype=float)
                n_tr = len(arr)
                wins = int(np.sum(arr > 0.5))
                bes = int(np.sum(np.abs(arr) <= 0.5))
                losses = int(np.sum(arr < -0.5))
                wr = (wins / n_tr) * 100.0
                total_pnl = float(np.sum(arr))
                ev = total_pnl / (n_tr * STAKE)

                if ev >= 0.04 and n_tr >= 60:
                    verdict = "PROMETEDORA"
                elif ev > 0.0:
                    verdict = "POSITIVA LEVE"
                elif ev > -0.03:
                    verdict = "NEUTRAL"
                else:
                    verdict = "NEGATIVA"

                ranking_rows.append([
                    group,
                    strat_name,
                    mode_label,
                    n_tr,
                    round(n_tr / DAYS_MULT, 1),
                    f"{wins}/{bes}/{losses}",
                    round(wr, 2),
                    eq_wr,
                    round(ev, 4),
                    round(total_pnl, 2),
                    verdict,
                ])
                if not strat_name.startswith("6.") and n_tr >= 40:
                    mc_candidates.append((ev, group, strat_name, mode_label, all_pnls))

    ranking_rows.sort(key=lambda r: r[8], reverse=True)

    # Monte Carlo sobre las Top 5 combinaciones (1,000 meses de 30 días)
    mc_candidates.sort(key=lambda x: x[0], reverse=True)
    mc_rows = []
    for ev, group, strat_name, mode_label, pnls in mc_candidates[:5]:
        mc = run_mc_trades(pnls, DAYS_MULT)
        wr = round(float(np.mean(np.array(pnls) > 0.5) * 100.0), 2)
        mc_rows.append([
            group,
            strat_name,
            mode_label,
            wr,
            round(ev, 4),
            mc["trades_mes"],
            mc["mc_pnl_mes"],
            mc["mc_pct_pos"],
            mc["mc_dd_prom"],
            mc["mc_dd_p95"],
            mc["mc_calmar"],
        ])

    logger.info("Subiendo resultados a Google Sheets...")
    push_tab(
        "Calibración Multipliers",
        [
            "Mercado", "Grupo", "Multiplicador", "Comisión ($ en $10)",
            "% Comm s/Stake", "Recorrido TP 1:1", "Velas 15m (90d)", "Estado Deriv",
        ],
        cal_rows,
    )
    push_tab(
        "Ranking Multipliers (90d)",
        [
            "Grupo", "Estrategia (15m)", "Perfil SL/TP", "Total Trades",
            "Trades/Día", "W/BE/L", "% Acierto", "Equilibrio (%)",
            "Expectativa ($/$1)", "P&L 90d ($10 fijo)", "Veredicto",
        ],
        ranking_rows,
    )
    push_tab(
        "Monte Carlo Multipliers",
        [
            "Grupo", "Estrategia", "Perfil SL/TP", "% Acierto", "EV ($/$1)",
            "Trades/Mes", "P&L Mensual Prom MC ($)", "% Meses Verdes MC",
            "DD Prom MC ($)", "Peor DD P95 MC ($)", "Calmar (Ret/DD)",
        ],
        mc_rows,
    )
    logger.info("¡Laboratorio Deriv Multipliers completado!")


if __name__ == "__main__":
    asyncio.run(run_lab_multipliers())
