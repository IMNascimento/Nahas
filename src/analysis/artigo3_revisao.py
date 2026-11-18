#!/usr/bin/env python
"""
Artigo 3, revisao (nov/2026): comparacoes pedidas pelo parecer, todas sobre as predicoes
ja exportadas da grade artigo1_principal_H1 (nenhum treino novo), H = 1.

Para cada ativo, previsor (persistencia com a escala ancorada; LSTM/Transformer/linear sob
Z global, Z por janela e ancorada) e alpha in {0,10; 0,05}:

  Conformal (calibracao = validacao):
    split_raw, lsc                         split estatico, residuo bruto / escalado por s(W)
    split_raw_roll, lsc_roll               split com calibracao rolante (ultimos 1000 escores)
    mondrian_raw, mondrian_lsc             split condicional por tercil de vol 24 h (limiares da calibracao)
    aci_{raw,lsc}_exp_g{gamma}             ACI com janela expansiva (a do texto original)
    aci_{raw,lsc}_w{W}_g{gamma}            ACI com janela rolante W in {500,1000,2000}, gamma in {0,005;0,01;0,05}
    agaci_{raw,lsc}                        AgACI (Zaffran et al. 2022): agregacao EWA dos limites de ACI com varios gamma
    dtaci_{raw,lsc}                        DtACI (Gibbs & Candes 2024)
  Em torno da persistencia, sem conformal:
    garch_t                                GARCH(1,1)-t reestimado a cada 720 h em 1 ano de retornos; quantil t
    fhs                                    filtered historical simulation: quantis empiricos dos residuos
                                           padronizados GARCH das ultimas 2000 h
    lsc_garch                              split conformal com s = p_t * sigma_GARCH (troca de sigma_W por GARCH)
    qr                                     regressao quantilica linear de r_{t+1} em [1, |r_t|, sigma24, sigma96],
                                           ajustada na calibracao

Intervalo infinito (quantil com indice > n) e substituido pelo maior escore do conjunto de
calibracao corrente ("cap"); o numero de horas em que isso ocorreu e reportado (n_inf).

Metricas: cobertura, largura media/mediana (% de p_t), interval score (% de p_t), Kupiec (POF),
Christoffersen (independencia e condicional), DM (HLN, Newey-West 24) do IS horario contra o
lsc do mesmo previsor, cobertura condicional em variaveis que s(W) nao usa (sessao UTC, fim de
semana, tercil da vol realizada FUTURA de 24 h, |r_{t+1}| > 3 sigma_W), cobertura rolante de 720 h.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=../.libs_analise ../venv/bin/python analysis/artigo3_revisao.py --out results/artigo3_revisao
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import sys
import time
import warnings
from collections import deque

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

GRID = "artigo1_principal_H1"
ALPHAS = (0.10, 0.05)
GAMMAS = (0.005, 0.01, 0.05)
JANELAS = (500, 1000, 2000)
ROLL_SPLIT = 1000
REFIT_H = 720
GARCH_JANELA = 8760
FHS_JANELA = 2000
ROLL_COV = 720


# ---------------------------------------------------------------- dados
def rotulo_norm(n):
    if n.get("strategy") == "global" and n.get("scaler_type") == "standard":
        return "global"
    if n.get("strategy") == "local" and n.get("y_mode") == "zscore_target":
        return "window"
    if n.get("strategy") == "local" and n.get("y_mode") == "anchored":
        return "anchored"
    return None


def listar(grid_root):
    out = []
    for p in sorted(glob.glob(os.path.join(grid_root, "*", "provenance.json"))):
        j = json.load(open(p))
        norm = rotulo_norm(j["config"].get("normalization", {}))
        if norm is None:
            continue
        d = os.path.dirname(p)
        te = [c for c in glob.glob(os.path.join(d, "csv", "results_*.csv")) if "results_val_" not in c]
        va = glob.glob(os.path.join(d, "csv", "results_val_*.csv"))
        if te and va:
            out.append((j["written_at"], j["config"]["symbol"], j["model_type"], norm, te[0], va[0]))
    # execucoes repetidas da mesma configuracao (reexecucao LSTM rodada duas vezes): fica a mais recente
    ult = {}
    for e in sorted(out):
        ult[e[1:4]] = e[1:]
    return list(ult.values())


def precos(symbol):
    from database.model_nocapital import PriceHistory
    df = PriceHistory.get_between_dates(start_date="2020-06-01 00:00:00", end_date="2024-11-12 00:00:00",
                                        symbol=symbol, interval="1h")
    s = pd.Series(df["close"].to_numpy(float), index=pd.to_datetime(df["timestamp"]))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def carregar(csv, px):
    """H=1: timestamp do CSV = alvo; origem = ts - 1 h."""
    df = pd.read_csv(csv)
    df = df[df["step"] == 1].copy()
    ts = pd.to_datetime(df["timestamp"])
    df["origem"] = (ts - pd.Timedelta(hours=1)).to_numpy()
    df["p_t"] = px.reindex(df["origem"]).to_numpy()
    df = df[np.isfinite(df["p_t"])].reset_index(drop=True)
    return df


# ---------------------------------------------------------------- utilidades de intervalo
def is_series(y, lo, hi, alpha):
    w = hi - lo
    return w + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def kupiec(hit, alpha):
    n = len(hit); x = int(n - hit.sum())          # x = falhas
    pi = x / n
    if x == 0 or x == n:
        return float("nan")
    ll0 = (n - x) * math.log(1 - alpha) + x * math.log(alpha)
    ll1 = (n - x) * math.log(1 - pi) + x * math.log(pi)
    return float(stats.chi2.sf(-2 * (ll0 - ll1), 1))


def christoffersen(hit, alpha):
    f = (~hit.astype(bool)).astype(int)            # 1 = falha
    a, b = f[:-1], f[1:]
    n00 = int(np.sum((a == 0) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0))); n11 = int(np.sum((a == 1) & (b == 1)))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    def L(k, q):
        return k * math.log(q) if k > 0 and q > 0 else 0.0
    l0 = L(n00 + n10, 1 - p) + L(n01 + n11, p)
    l1 = L(n00, 1 - p01) + L(n01, p01) + L(n10, 1 - p11) + L(n11, p11)
    lr_ind = -2 * (l0 - l1)
    p_ind = float(stats.chi2.sf(lr_ind, 1))
    n = len(hit); x = int(f.sum()); pi = x / n
    if 0 < x < n:
        lr_pof = -2 * (((n - x) * math.log(1 - alpha) + x * math.log(alpha)) - ((n - x) * math.log(1 - pi) + x * math.log(pi)))
        p_cc = float(stats.chi2.sf(lr_pof + lr_ind, 2))
    else:
        p_cc = float("nan")
    return p_ind, p_cc, p11


def dm(d, lag=24):
    """DM com variancia Newey-West (Bartlett) e correcao HLN; d = perda_A - perda_B."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    n = len(d); m = d.mean(); e = d - m
    v = np.dot(e, e) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * np.dot(e[k:], e[:-k]) / n
    if v <= 0:
        return float("nan"), float("nan")
    s = m / math.sqrt(v / n)
    h = 1
    s *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))


def qconf(sorted_scores, a):
    n = len(sorted_scores)
    a = min(max(a, 1e-9), 1 - 1e-9)
    k = math.ceil((n + 1) * (1 - a))
    if k > n:
        return sorted_scores[-1], True
    return sorted_scores[max(k, 1) - 1], False


# ---------------------------------------------------------------- construcoes conformais
def split_static(sc_cal, sc_te_scale, yhat, alpha):
    q, inf = qconf(np.sort(sc_cal), alpha)
    return yhat - q * sc_te_scale, yhat + q * sc_te_scale, int(inf) * len(yhat)


def roll_quantile_path(sc_cal, sc_te, alpha, janela, gamma=None):
    """Split rolante (gamma=None) ou ACI (janela=None -> expansiva). Devolve q_t, n_inf, alpha_t."""
    ini = list(sc_cal) if janela is None else list(sc_cal[-janela:])
    srt = sorted(ini)
    dq = deque(ini)
    n = len(sc_te)
    q = np.empty(n); al = np.empty(n); ninf = 0
    a_t = alpha
    for t in range(n):
        q[t], inf = qconf(srt, a_t if gamma is not None else alpha)
        ninf += inf
        al[t] = a_t
        if gamma is not None:
            err = 1.0 if sc_te[t] > q[t] else 0.0
            a_t = a_t + gamma * (alpha - err)
        v = float(sc_te[t])
        bisect.insort(srt, v); dq.append(v)
        if janela is not None and len(dq) > janela:
            old = dq.popleft()
            del srt[bisect.bisect_left(srt, old)]
    return q, ninf, al


def pinball(u, y, tau):
    d = y - u
    return np.maximum(tau * d, (tau - 1) * d)


def agaci(sc_cal, sc_te, scale_te, yhat, y, alpha, janela=1000):
    """AgACI: experts = ACI(gamma) para gamma em grade; limites inferior e superior agregados por
    EWA com perda pinball (quantis alpha/2 e 1-alpha/2), pesos atualizados apos ver y_t."""
    gr = (0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
    los, his = [], []
    for g in gr:
        q, _, _ = roll_quantile_path(sc_cal, sc_te, alpha, janela, g)
        los.append(yhat - q * scale_te); his.append(yhat + q * scale_te)
    los = np.array(los); his = np.array(his)
    K, n = los.shape
    lo = np.empty(n); hi = np.empty(n)
    wl = np.ones(K) / K; wh = np.ones(K) / K
    escala = np.median(np.abs(y - yhat)) + 1e-12
    eta = math.sqrt(8 * math.log(K) / n) / escala * 10
    for t in range(n):
        lo[t] = wl @ los[:, t]; hi[t] = wh @ his[:, t]
        wl *= np.exp(-eta * pinball(los[:, t], y[t], alpha / 2)); wl /= wl.sum()
        wh *= np.exp(-eta * pinball(his[:, t], y[t], 1 - alpha / 2)); wh /= wh.sum()
    return lo, hi, 0


def dtaci(sc_cal, sc_te, alpha, janela=1000, I=500):
    """DtACI (Gibbs & Candes 2024, alg. 1, versao deterministica: alpha_t = media ponderada)."""
    gr = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128])
    K = len(gr)
    sigma = 1 / (2 * I)
    eta = math.sqrt(3 / I) * math.sqrt((math.log(K * I) + 2) / ((1 - alpha) ** 2 * alpha ** 3))
    ak = np.full(K, alpha); w = np.ones(K)
    ini = list(sc_cal[-janela:]); srt = sorted(ini); dq = deque(ini)
    n = len(sc_te); q = np.empty(n); ninf = 0
    for t in range(n):
        p = w / w.sum()
        a_t = float(p @ ak)
        q[t], inf = qconf(srt, a_t); ninf += inf
        # beta_t: maior nivel em que y_t ainda e coberto = fracao de escores >= escore de teste
        nn = len(srt)
        beta = 1 - bisect.bisect_left(srt, float(sc_te[t])) / (nn + 1)
        loss = np.where(beta < ak, (1 - alpha) * (ak - beta), alpha * (beta - ak))   # pinball(beta, alpha_k)
        w = w * np.exp(-eta * loss); w = w / w.sum()          # normaliza (evita underflow)
        w = (1 - sigma) * w + sigma / K
        err = (beta < ak).astype(float)
        ak = ak + gr * (alpha - err)
        v = float(sc_te[t]); bisect.insort(srt, v); dq.append(v)
        if len(dq) > janela:
            del srt[bisect.bisect_left(srt, dq.popleft())]
    return q, ninf


# ---------------------------------------------------------------- GARCH, FHS, QR
def garch_sigmas(r, ts, inicio_idx):
    """sigma_{t+1|t} (em retorno, nao %) para t >= inicio_idx - 1, GARCH(1,1)-t reestimado a cada
    REFIT_H horas em GARCH_JANELA retornos anteriores. r[t] = log(p_t/p_{t-1}). Devolve (sig, nu)."""
    from arch import arch_model
    n = len(r)
    sig = np.full(n, np.nan); nu = np.full(n, np.nan)
    for b0 in range(inicio_idx, n, REFIT_H):
        a0 = max(1, b0 - GARCH_JANELA)
        am = arch_model(100 * r[a0:b0], mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
        res = am.fit(disp="off", show_warning=False)
        b1 = min(n, b0 + REFIT_H)
        # filtra com parametros fixos sobre [a0, b1): cond_vol[i] usa so r ate i-1
        fx = arch_model(100 * r[a0:b1], mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fix(res.params)
        cv = np.asarray(fx.conditional_volatility) / 100
        sig[b0:b1] = cv[b0 - a0:]
        nu[b0:b1] = res.params["nu"]
    return sig, nu


# ---------------------------------------------------------------- avaliacao
def avaliar_intervalo(nome, y, lo, hi, p, alpha, n_inf, extra, ref_is=None):
    hit = (y >= lo) & (y <= hi)
    isr = 100 * is_series(y / p, lo / p, hi / p, alpha)
    w = 100 * (hi - lo) / p
    pi, pcc, p11 = christoffersen(hit, alpha)
    out = {"construction": nome, "alpha": alpha, "coverage": float(hit.mean()), "width": float(np.mean(w)),
           "median_width": float(np.median(w)), "is": float(np.mean(isr)), "n_inf": int(n_inf), "n": len(y),
           "kupiec_p": kupiec(hit, alpha), "chr_ind_p": pi, "chr_cc_p": pcc, "p_miss_after_miss": p11}
    # condicional em variaveis que s(W) nao usa
    for var, g in extra.items():
        covs = [float(hit[g == k].mean()) for k in sorted(set(g.tolist())) if np.sum(g == k) > 30]
        out[f"cov_{var}_min"] = min(covs); out[f"cov_{var}_max"] = max(covs)
        out[f"gap_{var}"] = max(covs) - min(covs)
    out["cov_bigmove"] = float(hit[extra["_bigmove"] == 1].mean()) if np.any(extra["_bigmove"] == 1) else np.nan
    if ref_is is not None:
        out["dm_vs_lsc"], out["dm_vs_lsc_p"] = dm(isr - ref_is)
    return out, isr, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "grid"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    filt = dict(kv.split("=") for kv in a.only.split(",") if kv)
    execs = listar(os.path.join(a.grid_root, GRID))
    linhas, rolling, dm_persist = [], {}, []
    t0 = time.time()
    for symbol in sorted(set(e[0] for e in execs)):
        if filt.get("symbol", symbol) != symbol:
            continue
        px = precos(symbol)
        lr = np.log(px).diff()
        sig24 = lr.rolling(24).std(); sig96 = lr.rolling(96).std()
        fut24 = lr[::-1].rolling(24).std()[::-1].shift(-1)       # vol de r_{t+1..t+24}
        # GARCH sobre a serie inteira de retornos; sig_next[t] = sigma_{t+1|t}
        r_arr = lr.fillna(0).to_numpy()
        ex_an = [e for e in execs if e[0] == symbol and e[2] == "anchored"][0]
        va_an = carregar(ex_an[4], px)
        i0 = int(px.index.get_indexer([va_an["origem"].iloc[0]])[0]) - 1
        sg, nu = garch_sigmas(r_arr, px.index, i0)
        sig_next = pd.Series(np.concatenate([sg[1:], [np.nan]]), index=px.index)
        nu_next = pd.Series(np.concatenate([nu[1:], [np.nan]]), index=px.index)
        z_std = pd.Series(r_arr / np.where(np.isfinite(sg), sg, np.nan), index=px.index)   # residuo padronizado em t
        print(f"[{time.time()-t0:5.0f}s] {symbol}: GARCH pronto", flush=True)

        prevs = []
        for sym, mod, norm, te_csv, va_csv in execs:
            if sym != symbol or filt.get("model", mod) != mod:
                continue
            prevs.append((mod, norm, carregar(va_csv, px), carregar(te_csv, px)))
        te_an = carregar(ex_an[3], px)
        prevs.append(("persistence", "anchored", va_an.assign(predicted_value=va_an["p_t"]),
                      te_an.assign(predicted_value=te_an["p_t"])))
        is_lsc_ref = {}
        for mod, norm, va, te in prevs:
            y, yh, s, p = (te[c].to_numpy(float) for c in ("real_value", "predicted_value", "scale", "p_t"))
            yc, yhc, sc = (va[c].to_numpy(float) for c in ("real_value", "predicted_value", "scale"))
            o = te["origem"]; oc = va["origem"]
            g24c = sig24.reindex(oc).to_numpy(); g24 = sig24.reindex(o).to_numpy()
            ts = pd.DatetimeIndex(o)
            sw = s / np.abs(p)                                    # sigma_W (sqrt(1)=1) sob a escala ancorada
            extra = {"session": (ts.hour // 8).to_numpy(), "weekend": (ts.dayofweek >= 5).astype(int),
                     "futvol": np.digitize(fut24.reindex(o).to_numpy(), np.nanquantile(fut24.reindex(o).to_numpy(), [1/3, 2/3])),
                     "_bigmove": (np.abs(np.log(y / p)) > 3 * (sigma96 := sig96.reindex(o).to_numpy())).astype(int)}
            raw_c, raw_t = np.abs(yc - yhc), np.abs(y - yh)
            lsc_c, lsc_t = raw_c / sc, raw_t / s
            for alpha in ALPHAS:
                cons = {}
                cons["split_raw"] = split_static(raw_c, np.ones_like(y), yh, alpha)
                cons["lsc"] = split_static(lsc_c, s, yh, alpha)
                q, ni, _ = roll_quantile_path(raw_c, raw_t, alpha, ROLL_SPLIT); cons["split_raw_roll"] = (yh - q, yh + q, ni)
                q, ni, _ = roll_quantile_path(lsc_c, lsc_t, alpha, ROLL_SPLIT); cons["lsc_roll"] = (yh - q * s, yh + q * s, ni)
                # Mondrian por tercil de sigma24 (limiares da calibracao)
                th = np.nanquantile(g24c, [1/3, 2/3]); gc = np.digitize(g24c, th); gt = np.digitize(g24, th)
                for nome, scc, sct, mult in (("mondrian_raw", raw_c, raw_t, np.ones_like(y)), ("mondrian_lsc", lsc_c, lsc_t, s)):
                    lo = np.empty_like(y); hi = np.empty_like(y)
                    for k in range(3):
                        qk, _ = qconf(np.sort(scc[gc == k]), alpha)
                        m = gt == k; lo[m] = yh[m] - qk * mult[m]; hi[m] = yh[m] + qk * mult[m]
                    cons[nome] = (lo, hi, 0)
                completo = mod in ("persistence",) or (mod == "lstm" and norm == "anchored")
                for g in (GAMMAS if completo else (0.005,)):
                    for jan in ((None,) + JANELAS if completo else (None, 1000)):
                        tag = "exp" if jan is None else f"w{jan}"
                        q, ni, _ = roll_quantile_path(raw_c, raw_t, alpha, jan, g); cons[f"aci_raw_{tag}_g{g}"] = (yh - q, yh + q, ni)
                        q, ni, _ = roll_quantile_path(lsc_c, lsc_t, alpha, jan, g); cons[f"aci_lsc_{tag}_g{g}"] = (yh - q * s, yh + q * s, ni)
                if completo:
                    cons["agaci_raw"] = agaci(raw_c, raw_t, np.ones_like(y), yh, y, alpha)
                    cons["agaci_lsc"] = agaci(lsc_c, lsc_t, s, yh, y, alpha)
                    q, ni = dtaci(raw_c, raw_t, alpha); cons["dtaci_raw"] = (yh - q, yh + q, ni)
                    q, ni = dtaci(lsc_c, lsc_t, alpha); cons["dtaci_lsc"] = (yh - q * s, yh + q * s, ni)
                if mod == "persistence":
                    sn = sig_next.reindex(o).to_numpy(); nn = nu_next.reindex(o).to_numpy()
                    tq = stats.t.ppf(1 - alpha / 2, nn) * np.sqrt((nn - 2) / nn)
                    cons["garch_t"] = (p * np.exp(-tq * sn), p * np.exp(tq * sn), 0)
                    # FHS: quantis dos residuos padronizados das ultimas FHS_JANELA horas antes de t
                    zz = z_std.to_numpy(); idx = px.index.get_indexer(o)
                    lo = np.empty_like(y); hi = np.empty_like(y)
                    for i, ii in enumerate(idx):
                        win = zz[max(0, ii - FHS_JANELA + 1): ii + 1]; win = win[np.isfinite(win)]
                        ql, qh = np.quantile(win, [alpha / 2, 1 - alpha / 2])
                        lo[i] = p[i] * np.exp(sn[i] * ql); hi[i] = p[i] * np.exp(sn[i] * qh)
                    cons["fhs"] = (lo, hi, 0)
                    snc = sig_next.reindex(oc).to_numpy(); pc = va["p_t"].to_numpy(float)
                    okc = np.isfinite(snc)
                    cons["lsc_garch"] = split_static(raw_c[okc] / (pc[okc] * snc[okc]), p * sn, yh, alpha)
                    # QR linear em retornos
                    import statsmodels.api as sm
                    def X(oo):
                        return np.column_stack([np.ones(len(oo)), np.abs(lr.reindex(oo).to_numpy()),
                                                sig24.reindex(oo).to_numpy(), sig96.reindex(oo).to_numpy()])
                    rc = np.log(yc / va["p_t"].to_numpy(float)); Xc = X(oc); ok = np.isfinite(Xc).all(1) & np.isfinite(rc)
                    Xt = X(o)
                    bl = sm.QuantReg(rc[ok], Xc[ok]).fit(q=alpha / 2).params
                    bh = sm.QuantReg(rc[ok], Xc[ok]).fit(q=1 - alpha / 2).params
                    cons["qr"] = (p * np.exp(Xt @ bl), p * np.exp(Xt @ bh), 0)
                lo_l, hi_l, _ = cons["lsc"]
                ref = 100 * is_series(y / p, lo_l / p, hi_l / p, alpha)
                if alpha == 0.10:
                    is_lsc_ref[(mod, norm)] = ref
                for nome, (lo, hi, ni) in cons.items():
                    ok = np.isfinite(lo) & np.isfinite(hi)
                    r, isr, hit = avaliar_intervalo(nome, y[ok], lo[ok], hi[ok], p[ok], alpha, ni,
                                                    {k: v[ok] for k, v in extra.items()},
                                                    None if nome == "lsc" else ref[ok])
                    r.update(symbol=symbol, model=mod, norm=norm, n_dropped=int((~ok).sum()))
                    linhas.append(r)
                    if alpha == 0.10 and mod == "persistence" and nome in ("split_raw", "lsc", "aci_raw_w1000_g0.005",
                                                                           "aci_raw_exp_g0.005", "garch_t", "fhs", "lsc_roll", "agaci_raw"):
                        rolling[f"{symbol}__{nome}"] = pd.Series(hit.astype(float)).rolling(ROLL_COV).mean().to_numpy()
                        rolling[f"{symbol}__ts"] = np.asarray(o[ok].astype("int64"))
            print(f"[{time.time()-t0:5.0f}s] {symbol} {mod:12s} {norm:8s} ok", flush=True)
        # DM do IS: persistencia vs cada previsor treinado (lsc, alpha=0.10)
        rp = is_lsc_ref[("persistence", "anchored")]
        for (mod, norm), ri in is_lsc_ref.items():
            if mod == "persistence" or len(ri) != len(rp):
                continue
            st, pv = dm(ri - rp)
            dm_persist.append({"symbol": symbol, "model": mod, "norm": norm, "is_model": float(ri.mean()),
                               "is_persist": float(rp.mean()), "dm": st, "p": pv})
    pd.DataFrame(linhas).to_csv(os.path.join(a.out, "metodos.csv"), index=False)
    pd.DataFrame(dm_persist).to_csv(os.path.join(a.out, "dm_persistencia.csv"), index=False)
    np.savez_compressed(os.path.join(a.out, "rolling_cov.npz"), **rolling)
    print(f"{len(linhas)} linhas, {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
