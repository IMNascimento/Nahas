#!/usr/bin/env python
"""
Artigo 6 — reanalise pedida na revisao (sem GPU).

1. Encompassing e Clark-West nas 60 execucoes de artigo6_pipelines:
   - lambda de Harvey, Leybourne e Newbold (1998): e_RW = lambda (e_RW - e_M) + u, isto e
     delta = lambda * delta_hat + u (sem intercepto). Bater a persistencia na amostra <=> lambda_hat > 1/2.
     Testes H0: lambda = 0 e H0: lambda = 1/2 com variancia HAC (Newey-West).
   - Mincer-Zarnowitz sobre incrementos: delta = a + b * delta_hat + u (HAC).
   - Clark e West (2007): f = delta^2 - [(delta - delta_hat)^2 - delta_hat^2], teste unilateral E f > 0 (HAC).
2. Benchmarks lineares no mesmo periodo de teste: passeio aleatorio com drift (media do log-retorno no
   treino) e AR(p) linear nos log-retornos (p de 1 a 24 por BIC no treino; coeficientes fixos), ambos
   convertidos em incremento de preco delta_hat = p_t (exp(r_hat) - 1). Particao de treino = a mesma das
   execucoes (provenance.json, split.train).
3. Monte Carlo de tamanho e poder: incrementos GARCH(1,1) com inovacoes t(5), n = 9481, sinal x_t ~ N(0,1)
   observado com corr(delta, sigma x) = rho; previsao otima delta_hat = rho sigma_t x_t (razao de desvios = rho)
   e sobre-aposta k = 3 vezes a otima. Taxa de rejeicao unilateral a 5% de DM (a favor do modelo),
   Clark-West e do teste de rho (t HAC de delta sobre delta_hat).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=../.libs_analise:. ../venv/bin/python analysis/artigo6_revisao.py \
        --art <pasta do artigo> [--reps 2000] [--procs 4]
Saidas: results/artigo6_revisao/*.csv e, na pasta do artigo, tables/tab_encompassing.tex e tables/tab_mc.tex.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

GRID = "artigo6_pipelines"
OUT = os.path.join("results", "artigo6_revisao")
PIPE = {"lstm": "LSTM", "cnn_lstm": "CNN-LSTM", "transformer": "Transformer"}


def nw_lag(n):
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def lrv(u, lag):
    """Variancia de longo prazo de Newey-West (Bartlett) de uma serie centrada."""
    u = np.asarray(u, float) - np.mean(u)
    n = len(u)
    s = u @ u / n
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / n
    return s


def mean_test(f):
    """t HAC para E f = 0."""
    n = len(f)
    return float(np.mean(f) / np.sqrt(lrv(f, nw_lag(n)) / n))


def ols_hac(y, X):
    """OLS com covariancia HAC (Newey-West, Bartlett); devolve beta e erros-padrao."""
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    g = X * u[:, None]
    lag = nw_lag(n)
    S = g.T @ g / n
    for j in range(1, lag + 1):
        G = g[j:].T @ g[:-j] / n
        S += (1 - j / (lag + 1)) * (G + G.T)
    V = n * XtX_inv @ S @ XtX_inv
    return b, np.sqrt(np.diag(V))


def stats_increments(dl, dh):
    """Encompassing, MZ, CW, DM, rho para incrementos realizados dl e previstos dh."""
    n = len(dl)
    out = {"n": n}
    if np.allclose(dh, 0):
        return out
    (lam,), (se_l,) = ols_hac(dl, dh[:, None])
    out.update(lam=lam, lam_se=se_l, t_lam0=lam / se_l, t_lam_half=(lam - 0.5) / se_l)
    b, se = ols_hac(dl, np.column_stack([np.ones(n), dh]))
    out.update(mz_a=b[0], mz_b=b[1], mz_b_se=se[1], t_mz_b0=b[1] / se[1], t_mz_b1=(b[1] - 1) / se[1])
    f_cw = dl ** 2 - ((dl - dh) ** 2 - dh ** 2)
    out["cw"] = mean_test(f_cw)
    d = (dl - dh) ** 2 - dl ** 2
    out["dm"] = mean_test(d)               # negativo favorece o modelo
    out["rho"] = float(np.corrcoef(dl, dh)[0, 1])
    out["U"] = float(np.sqrt(np.mean((dl - dh) ** 2) / np.mean(dl ** 2)))
    out["sd_ratio"] = float(np.std(dh) / np.std(dl))
    out["beats_rw"] = bool(2 * np.mean(dl * dh) > np.mean(dh ** 2))
    nz = dl != 0
    out["da"] = float(np.mean(np.sign(dh[nz]) == np.sign(dl[nz])))
    out["share_up_pred"] = float(np.mean(dh[nz] > 0))
    out["share_up_real"] = float(np.mean(dl[nz] > 0))
    # decomposicao da covariancia em sinal e magnitude: E[dl dh] = E[|dl||dh| s], s = +1 se acerta o sinal
    s = np.sign(dl * dh)
    w = np.abs(dl * dh)
    out["da_weighted"] = float(np.sum(w * (s > 0)) / np.sum(w)) if np.sum(w) > 0 else np.nan
    return out


def increments(run_dir):
    f = [x for x in glob.glob(os.path.join(run_dir, "csv", "results_*.csv")) if "_val_" not in x][0]
    t = pd.read_csv(f, parse_dates=["timestamp"])
    t = t[t["step"] == 1].reset_index(drop=True)
    ok = t["timestamp"].diff().dt.total_seconds().eq(3600)
    last = t["real_value"].shift(1)
    return t[ok].reset_index(drop=True), (t["real_value"] - last)[ok].to_numpy(float), (t["predicted_value"] - last)[ok].to_numpy(float)


def parte_runs(grid_root):
    summ = json.load(open(os.path.join(grid_root, GRID, "grid_summary.json")))["summary"]
    rows, ref = [], {}
    for r in summ:
        d = os.path.join(grid_root, GRID, r["run_id"])
        pv = json.load(open(os.path.join(d, "provenance.json")))
        cfg = pv["config"]
        nrm = cfg["normalization"]
        norm_ = "global" if nrm.get("strategy") == "global" else "anchored"
        t, dl, dh = increments(d)
        st = stats_increments(dl, dh)
        rows.append({"symbol": cfg["symbol"], "model": pv["model_type"], "norm": norm_, "seed": pv["seed"],
                     "run_id": r["run_id"], **st})
        ref.setdefault(cfg["symbol"], (t, dl, pv["split"]))
    return pd.DataFrame(rows), ref


def carregar_precos(symbol, ini, fim):
    from database.model_nocapital import PriceHistory
    df = PriceHistory.get_between_dates(start_date=ini, end_date=fim, symbol=symbol, interval="1h")
    df = df[df.get("currency", "USDT") == "USDT"] if "currency" in df.columns else df
    return df.drop_duplicates("timestamp").set_index("timestamp")["close"].astype(float).sort_index()


def parte_benchmarks(ref):
    rows = []
    for sym, (t, dl, split) in ref.items():
        fim_treino = pd.Timestamp(split["train"]["last_timestamp"])
        px = carregar_precos(sym, "2017-08-18 00:00:00", "2024-11-11 23:59:59")
        r = np.log(px).diff()
        r_tr = r[(r.index <= fim_treino)].dropna()
        mu = float(r_tr.mean())
        # AR(p) por BIC no treino
        best = None
        y_all = r_tr.to_numpy()
        for p in range(1, 25):
            Y = y_all[24:]
            X = np.column_stack([np.ones(len(Y))] + [y_all[24 - k:-k] for k in range(1, p + 1)])
            b = np.linalg.lstsq(X, Y, rcond=None)[0]
            res = Y - X @ b
            bic = len(Y) * np.log(res @ res / len(Y)) + (p + 1) * np.log(len(Y))
            if best is None or bic < best[0]:
                best = (bic, p, b)
        _, p, b = best
        # previsoes no teste: origem = hora anterior a cada timestamp de t
        ts = pd.DatetimeIndex(t["timestamp"])
        origem = ts - pd.Timedelta(hours=1)
        p_t = px.reindex(origem).to_numpy()
        lags = np.column_stack([r.reindex(origem - pd.Timedelta(hours=k - 1)).to_numpy() for k in range(1, p + 1)])
        r_ar = b[0] + lags @ b[1:]
        for nome, rh in (("RW with drift", np.full(len(ts), mu)), (f"AR({p}) on log returns", r_ar)):
            dh = p_t * (np.exp(rh) - 1.0)
            ok = np.isfinite(dh)
            st = stats_increments(dl[ok], dh[ok])
            rows.append({"symbol": sym, "benchmark": nome, "p": p, "mu_train": mu, "n_ok": int(ok.sum()), **st})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Monte Carlo
def _rep(args):
    rho, k, n, seed = args
    rng = np.random.default_rng(seed)
    a, b_, nu = 0.08, 0.90, 5
    om = 1 - a - b_
    e = rng.standard_t(nu, size=n + 500) / np.sqrt(nu / (nu - 2))
    x = rng.standard_normal(n + 500)
    s2 = np.empty(n + 500); s2[0] = 1.0
    z = rho * x + np.sqrt(1 - rho ** 2) * e
    eps_prev = 0.0
    for t_ in range(n + 500):
        if t_ > 0:
            s2[t_] = om + a * eps_prev ** 2 + b_ * s2[t_ - 1]
        eps_prev = np.sqrt(s2[t_]) * z[t_]
    sig = np.sqrt(s2[500:]); x = x[500:]; z = z[500:]
    dl = sig * z
    dh = k * rho * sig * x if rho > 0 else k * 0.01 * sig * x   # sob rho = 0, um modelo com aposta pequena e sem habilidade
    d = (dl - dh) ** 2 - dl ** 2
    dm = mean_test(d)
    cw = mean_test(dl ** 2 - ((dl - dh) ** 2 - dh ** 2))
    (lam,), (se,) = ols_hac(dl, dh[:, None])
    c = norm.ppf(0.95)
    return (dm < -c, cw > c, lam / se > c, float(np.mean(d) < 0))


def parte_mc(reps, procs, n=9481):
    grid = [(rho, k) for rho in (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10) for k in (1.0, 3.0)]
    rows = []
    with ProcessPoolExecutor(procs) as ex:
        for gi, (rho, k) in enumerate(grid):
            args = [(rho, k, n, 10_000 * gi + i) for i in range(reps)]
            res = np.array(list(ex.map(_rep, args, chunksize=25)), float)
            rows.append({"rho": rho, "k": k, "reps": reps, "rej_dm": res[:, 0].mean(), "rej_cw": res[:, 1].mean(),
                         "rej_rho": res[:, 2].mean(), "share_mse_below_rw": res[:, 3].mean()})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tabelas
def tab_encompassing(df, bm, art):
    c = norm.ppf(0.95)
    rows = []
    g = df.groupby(["model", "norm", "symbol"], sort=False)
    for model in PIPE:
        for nm in ("global", "anchored"):
            for sym in ("BTCUSDT", "ETHUSDT"):
                x = g.get_group((model, nm, sym))
                med = x.median(numeric_only=True)
                n_l0 = int((x.t_lam0 > c).sum()); n_lh = int((x.t_lam_half > c).sum())
                n_cw = int((x.cw > c).sum()); n_dm = int((x.dm < -c).sum())
                rows.append(f"{PIPE[model]} & {nm} & {sym[:3]} & {med.lam:.2f} & {n_l0}/5 & {n_lh}/5 & {med.mz_b:.2f} & "
                            f"{med.cw:.2f} & {n_cw}/5 & {n_dm}/5 \\\\")
        rows.append("\\addlinespace")
    for _, b in bm.iterrows():
        rows.append(f"\\multicolumn{{2}}{{l}}{{{b.benchmark}}} & {b.symbol[:3]} & {b.lam:.2f} & {int(b.t_lam0 > c)}/1 & {int(b.t_lam_half > c)}/1 & "
                    f"{'--' if 'drift' in b.benchmark else f'{b.mz_b:.2f}'} & {b.cw:.2f} & {int(b.cw > c)}/1 & {int(b.dm < -c)}/1 \\\\")
    cap = ("Encompassing and nested-model tests against the random walk, same test samples as Table~\\ref{tab:pipelines}. "
           "$\\lambda$: median over seeds of the \\citet{HarveyLeybourneNewbold1998} encompassing coefficient from $\\delta=\\lambda\\hat\\delta+u$; "
           "the model beats the random walk in sample if and only if $\\hat\\lambda>1/2$. $\\lambda>0$, $\\lambda>\\tfrac12$: seeds in which the one-sided HAC test rejects $\\lambda=0$ or $\\lambda=\\tfrac12$ at 5\\%. "
           "MZ $b$: median slope of the Mincer-Zarnowitz regression of $\\delta$ on $\\hat\\delta$ (one for an efficient forecast). "
           "CW: median \\citet{ClarkWest2007} statistic and seeds with a one-sided rejection at 5\\%; DM: seeds with a one-sided DM rejection in favour of the model. "
           "Bottom rows: linear benchmarks estimated on the training partition (MZ slope undefined for the drift forecast, whose increment is almost constant).")
    linhas = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", f"\\caption{{{cap}}}", "\\label{tab:encompassing}",
              "\\begin{tabular}{@{}lllrrrrrrr@{}}", "\\toprule",
              "Pipeline & Target & Asset & $\\lambda$ & $\\lambda{>}0$ & $\\lambda{>}\\frac12$ & MZ $b$ & CW & CW+ & DM+ \\\\", "\\midrule",
              *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(art, "tables", "tab_encompassing.tex"), "w").write("\n".join(linhas) + "\n")


def tab_mc(mc, art):
    rows = []
    for rho in sorted(mc.rho.unique()):
        a = mc[(mc.rho == rho) & (mc.k == 1.0)].iloc[0]
        b = mc[(mc.rho == rho) & (mc.k == 3.0)].iloc[0]
        rows.append(f"{rho:.3f} & {rho**2*100:.3f} & {a.rej_dm:.3f} & {a.rej_cw:.3f} & {a.rej_rho:.3f} & {b.rej_dm:.3f} & {b.rej_cw:.3f} & {b.share_mse_below_rw:.2f} \\\\")
    reps = int(mc.reps.iloc[0])
    cap = (f"Size and power of tests against the random walk, Monte Carlo with {reps} replications of $n=9481$ hourly increments "
           "(GARCH(1,1) volatility with Student-$t_5$ innovations). The forecast uses a signal with correlation $\\rho$ to the next increment. "
           "Efficient bet: $\\hat\\delta=\\mathbb{E}[\\delta\\mid\\text{signal}]$, so that $\\sigma_{\\hat\\delta}/\\sigma_\\delta=\\rho$ and the MSE gain over the random walk is $\\rho^2$; "
           "over-bet: three times the efficient forecast, which loses to the random walk in population. Entries: one-sided rejection rates at 5\\%. "
           "Row $\\rho=0$: a forecast with no skill and a bet of 1\\% (3\\%) of the realized standard deviation.")
    linhas = ["\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3.5pt}", f"\\caption{{{cap}}}", "\\label{tab:mc}",
              "\\begin{tabular}{@{}rrrrrrrr@{}}", "\\toprule",
              " & & \\multicolumn{3}{c}{Efficient bet} & \\multicolumn{3}{c}{Over-bet ($\\times 3$)} \\\\",
              "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
              "$\\rho$ & gain (\\%) & DM & CW & $\\rho$ test & DM & CW & MSE$<$RW \\\\", "\\midrule",
              *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(art, "tables", "tab_mc.tex"), "w").write("\n".join(linhas) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--grid-root", default=os.path.join("results", "grid"))
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--skip-mc", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(a.art, "tables"), exist_ok=True)
    df, ref = parte_runs(a.grid_root)
    df.to_csv(os.path.join(OUT, "runs_encompassing.csv"), index=False)
    bm = parte_benchmarks(ref)
    bm.to_csv(os.path.join(OUT, "benchmarks.csv"), index=False)
    tab_encompassing(df, bm, a.art)
    c = norm.ppf(0.95)
    print(df.groupby("norm").agg(lam_gt_half=("t_lam_half", lambda s: int((s > c).sum())), lam_gt0=("t_lam0", lambda s: int((s > c).sum())),
                                 cw=("cw", lambda s: int((s > c).sum())), dm=("dm", lambda s: int((s < -c).sum())),
                                 beats=("beats_rw", "sum"), mzb=("mz_b", "median")).to_string())
    print(df.groupby(["model", "norm", "symbol"])[["lam", "mz_b", "cw", "dm", "rho", "da", "da_weighted", "share_up_pred", "share_up_real"]].median().round(3).to_string())
    print(bm.round(5).to_string())
    if not a.skip_mc:
        mc = parte_mc(a.reps, a.procs)
        mc.to_csv(os.path.join(OUT, "montecarlo.csv"), index=False)
        tab_mc(mc, a.art)
        print(mc.to_string())


if __name__ == "__main__":
    main()
