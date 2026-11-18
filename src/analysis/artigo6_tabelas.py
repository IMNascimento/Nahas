#!/usr/bin/env python
"""
Artigo 6 — tabelas (.tex) a partir da extracao de literatura
(<artigo>/extraction/papers.csv + rw_reference.csv) e, quando a grade
artigo6_pipelines existir, da reavaliacao dos pipelines.

    python analysis/artigo6_tabelas.py --art <pasta do artigo no Overleaf> [--grid-root results/grid]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# chaves do .bib comum que ja existiam com outro nome
KEYMAP = {"Seabe2023BiLSTM": "fractalfract7020203"}
ASSET = {"BTC": "BTC", "ETH": "ETH", "LTC": "LTC", "XRP": "XRP"}


def esc(s):
    return str(s).replace("%", "\\%").replace("&", "\\&").replace("_", "\\_")


def tab_papers(art):
    p = pd.read_csv(os.path.join(art, "extraction", "papers.csv"))
    r = pd.read_csv(os.path.join(art, "extraction", "rw_reference.csv"))
    rows = []
    n_assess = n_better = n_worse = n_ind = 0
    for _, a in p.iterrows():
        key = KEYMAP.get(a.key, a.key)
        rr = r[r.key == a.key]
        freq = {"daily": "d", "hourly": "h"}.get(str(a.frequency).split()[0], str(a.frequency)[:1])
        if rr.empty or rr.verdict.str.startswith("not assessable").all():
            # uma linha por artigo
            reason = rr.verdict.iloc[0] if not rr.empty else str(a.rw_verdict)
            reason = reason.replace("not assessable", "n/a").replace("normalized units", "normalized").replace("asset not in local DB; period NR", "asset not in database, period NR")
            metric = "normalized scale" if "normalized" in reason else "see sheet"
            period = "declared" if str(a.test_period_declared).startswith("yes") else ("partial" if str(a.test_period_declared).startswith("partial") else "NR")
            rows.append(f"\\citet{{{key}}} & {esc(a.assets).split('(')[0].strip()[:18]} & {freq} & {period} & {metric} & -- & {esc(reason)} \\\\")
            continue
        for _, x in rr.iterrows():
            n_assess += 1
            v = x.verdict
            n_better += v == "better"; n_worse += v == "worse"; n_ind += v == "indistinguishable"
            pm = esc(x.paper_metrics).replace("=", " ")
            # mesma metrica da persistencia: RMSE quando o artigo da RMSE, senao MAPE/MAE
            if "RMSE" in str(x.paper_metrics):
                rw = f"RMSE {x.rw_RMSE:,.1f}"
            elif "MAPE" in str(x.paper_metrics):
                rw = f"MAPE {x.rw_MAPE_pct:.2f}\\%"
            else:
                rw = f"MAE {x.rw_MAE:,.1f}"
            vlab = {"better": "better", "worse": "worse", "indistinguishable": "within 5\\%"}[v]
            rows.append(f"\\citet{{{key}}} & {x.asset} & {freq} & {x.test_start} to {x.test_end} & {pm} & {rw} & {vlab} \\\\")
    linhas = ["\\begin{table*}[p]", "\\centering", "\\scriptsize",
              "\\caption{Published pipelines and the naive reference on the same period. One row per assessable paper--asset pair and one row per paper whose test period is not declared or whose metrics are on a normalized scale. "
              "Fr.: d = daily, h = hourly; horizon one step in every row. The random-walk value is computed on the declared test period from the Binance USDT series (daily close = last hourly close of the UTC day). "
              "A reported value within $\\pm$5\\% of the persistence value is marked \\emph{within 5\\%} (indistinguishable). Full extraction in \\texttt{extraction/papers.csv}.}",
              "\\label{tab:papers}", "\\begin{tabular}{@{}p{2.6cm}p{1.5cm}p{0.45cm}p{2.5cm}>{\\raggedright\\arraybackslash}p{2.9cm}p{1.5cm}>{\\raggedright\\arraybackslash}p{1.9cm}@{}}", "\\toprule",
              "Paper & Asset & Fr. & Test period & Reported & Random walk & Verdict \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    os.makedirs(os.path.join(art, "tables"), exist_ok=True)
    open(os.path.join(art, "tables", "tab_papers.tex"), "w").write("\n".join(linhas) + "\n")
    print(f"papers: {len(p)} artigos, {n_assess} pares avaliaveis: better {n_better}, worse {n_worse}, indistinguishable {n_ind}")
    return p, r


PIPE = {"lstm": "LSTM", "cnn_lstm": "CNN-LSTM", "transformer": "Transformer"}
NORM = {"minmax": "global", "anchored": "anchored"}
PIPE_COLOR = {"lstm": "#2a78d6", "cnn_lstm": "#1baf7a", "transformer": "#eb6834"}


def _increments(run_dir):
    """delta e delta-hat a partir do CSV de teste (H=1, horas consecutivas): p_t = valor real da hora anterior."""
    f = [x for x in glob.glob(os.path.join(run_dir, "csv", "results_*.csv")) if "_val_" not in x][0]
    t = pd.read_csv(f, parse_dates=["timestamp"])
    t = t[t["step"] == 1].reset_index(drop=True)
    ok = t["timestamp"].diff().dt.total_seconds().eq(3600)
    last = t["real_value"].shift(1)
    return (t["real_value"] - last)[ok].to_numpy(float), (t["predicted_value"] - last)[ok].to_numpy(float)


def pesaran_timmermann(dl, dh):
    """Teste de Pesaran e Timmermann (1992) sobre os sinais (amostras com delta != 0).
    Devolve (estatistica, p bilateral, fracao de previsoes de alta); nan quando o sinal previsto e constante."""
    from scipy.stats import norm
    nz = dl != 0
    x, y = (dh[nz] > 0).astype(float), (dl[nz] > 0).astype(float)
    n, px, py = len(x), x.mean(), y.mean()
    if px in (0.0, 1.0):
        return float("nan"), float("nan"), float(px)
    P = float(np.mean(x == y))
    Ps = py * px + (1 - py) * (1 - px)
    vP = Ps * (1 - Ps) / n
    vPs = ((2 * py - 1) ** 2 * px * (1 - px) + (2 * px - 1) ** 2 * py * (1 - py)) / n + 4 * py * px * (1 - py) * (1 - px) / n ** 2
    st = (P - Ps) / np.sqrt(vP - vPs)
    return float(st), float(2 * norm.sf(abs(st))), float(px)


def tab_pipelines(art, grid_root):
    """Reavaliacao dos pipelines: uma linha por execucao (60) em extraction/pipelines_runs.csv."""
    from scipy.stats import binomtest
    summ = json.load(open(os.path.join(grid_root, "artigo6_pipelines", "grid_summary.json")))["summary"]
    falhas = [r for r in summ if r.get("run_id") is None or not np.isfinite(float(r["score_value"]))]
    if falhas:
        raise SystemExit(f"grade artigo6_pipelines com {len(falhas)} falhas")
    rows = []
    for r in summ:
        d = os.path.join(grid_root, "artigo6_pipelines", r["run_id"])
        m, pv = json.load(open(os.path.join(d, "metrics.json"))), json.load(open(os.path.join(d, "provenance.json")))
        b, cfg = m["baselines"], pv["config"]
        nrm = cfg["normalization"]
        norm = NORM[nrm.get("y_mode") or nrm.get("scaler_type")]
        dl, dh = _increments(d)
        nz = dl != 0
        hits = int(np.sum(np.sign(dh[nz]) == np.sign(dl[nz])))
        cz = b.get("constant_zero_normalized", {})
        pt, pt_p, up = pesaran_timmermann(dl, dh)
        rows.append({"symbol": cfg["symbol"], "model": pv["model_type"], "norm": norm, "seed": pv["seed"], "run_id": r["run_id"],
                     "rmse": b["model"]["rmse"], "rmse_rw": b["persistence"]["rmse"], "r2": b["model"]["r2"], "r2_rw": b["persistence"]["r2"],
                     "U": b["model"]["rmse"] / b["persistence"]["rmse"],
                     "rho": b["mimicry"]["corr_returns"], "bet": b["mimicry"]["bet_size_ratio"],
                     "sd_ratio": float(np.std(dh) / np.std(dl)),
                     "cond_exact": bool(2 * np.mean(dl * dh) > np.mean(dh ** 2)),
                     "da": hits / int(nz.sum()), "da_n": int(nz.sum()), "da_p": binomtest(hits, int(nz.sum()), 0.5).pvalue,
                     "pt": pt, "pt_p": pt_p, "share_up_pred": up, "share_up_real": float(np.mean(dl[nz] > 0)),
                     "dm": b["dm_model_vs_persistence"]["dm_stat"], "dm_p": b["dm_model_vs_persistence"]["p_value"],
                     "rmse_zero": cz.get("rmse"), "zero_eq_rw": bool(cz.get("equals_persistence")),
                     "corr_last": b["mimicry"]["corr_pred_vs_last_obs"]})
    df = pd.DataFrame(rows)
    df["cond_rho"] = df["rho"] > 0.5 * df["sd_ratio"]
    df.to_csv(os.path.join(art, "extraction", "pipelines_runs.csv"), index=False)
    print(f"pipelines: {len(df)} execucoes")
    return df


def _f(x, d=3):
    return f"{x:.{d}f}"


def tab_pipeline_table(df, art):
    """Mediana sobre as 5 sementes por pipeline, normalizacao e ativo."""
    rows = []
    g = df.groupby(["model", "norm", "symbol"], sort=False)
    for model in PIPE:
        for norm in ("global", "anchored"):
            for sym in ("BTCUSDT", "ETHUSDT"):
                x = g.get_group((model, norm, sym))
                med = x.median(numeric_only=True)
                const = int(x["pt"].isna().sum())
                n_pt = int(((x["pt"] > 0) & (x["pt_p"] < 0.05)).sum())
                pt_txt = "--" if const == 5 else _f(x["pt"].median(), 2)
                pt_n = "--$^{\\dagger}$" if const == 5 else f"{n_pt}/{5 - const}" + (f"$^{{\\dagger}}$" if const else "")
                n_win = int(((x["dm"] < 0) & (x["dm_p"] < 0.05)).sum())
                n_loss = int(((x["dm"] > 0) & (x["dm_p"] < 0.05)).sum())
                zero = f"{med.rmse_zero:,.1f}" + ("$^{\\ast}$" if x["zero_eq_rw"].all() else "")
                rows.append(f"{PIPE[model]} & {norm} & {sym[:3]} & {med.rmse:,.1f} & {med.rmse_rw:,.1f} & {_f(med.U, 4)} & "
                            f"{_f(med.r2, 3)} & {_f(med.rho)} & {_f(med.bet, 2)} & {_f(med.sd_ratio, 2)} & {_f(med.da)} & {pt_txt} & {pt_n} & "
                            f"{_f(med.dm, 2)} & {n_win}/{n_loss} & {zero} \\\\")
            rows.append("\\addlinespace")
    rows = rows[:-1]
    cap = ("Reimplemented pipelines under the protocol, hourly test partition (9481 one-step forecasts per run; BTC/USDT and ETH/USDT). "
           "Medians over five seeds; RMSE in USDT. $U$: model RMSE over random-walk RMSE. $R^2$: coefficient of determination on the price level (random walk: 0.999 on both assets). $\\rho$: correlation between predicted and realized increments; "
           "Bet: $\\mathbb{E}|\\hat{\\delta}|/\\mathbb{E}|\\delta|$; $\\sigma$ ratio: $\\sigma_{\\hat{\\delta}}/\\sigma_{\\delta}$. "
           "DA: directional accuracy over the samples with $\\delta\\neq 0$; PT: median Pesaran-Timmermann statistic and, after it, the seeds with a significantly positive value at 5\\% over the seeds where it is defined ($^{\\dagger}$: some seeds predict the same sign in every hour, so that DA equals the share of up or down moves and the test is undefined; -- in every seed). "
           "DM: Diebold-Mariano statistic against the random walk (negative favours the model); W/L: seeds with a significant win or loss at 5\\%. "
           "Zero: RMSE when the network output is replaced by zero in normalized units; $^{\\ast}$ equal to the random walk in every seed.")
    linhas = ["\\begin{table*}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
              f"\\caption{{{cap}}}", "\\label{tab:pipelines}",
              "\\begin{tabular}{@{}lllrrrrrrrrrrrrr@{}}", "\\toprule",
              "Pipeline & Target & Asset & RMSE & RMSE RW & $U$ & $R^2$ & $\\rho$ & Bet & $\\sigma$ ratio & DA & PT & PT+ & DM & W/L & Zero \\\\",
              "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(os.path.join(art, "tables", "tab_pipelines.tex"), "w").write("\n".join(linhas) + "\n")


def fig_skill_bet(df, art):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    xs = np.logspace(-4.2, 1.5, 300)
    for ax, sym in zip(axes, ("BTCUSDT", "ETHUSDT")):
        ax.fill_between(xs, 0.5 * xs, 1.0, color="#1baf7a", alpha=0.08, lw=0)
        ax.plot(xs, 0.5 * xs, color="#555555", lw=1.0)
        ax.axhline(0, color="#999999", lw=0.6)
        for model in PIPE:
            for norm, mk in (("global", "o"), ("anchored", "^")):
                x = df[(df.symbol == sym) & (df.model == model) & (df.norm == norm)]
                ax.scatter(x.sd_ratio, x.rho, s=22, marker=mk, facecolor=PIPE_COLOR[model] if norm == "anchored" else "none",
                           edgecolor=PIPE_COLOR[model], lw=1.0, label=f"{PIPE[model]}, {norm}")
        ax.set_xscale("log")
        ax.set_xlim(1.5e-4, 20)
        ax.set_ylim(-0.04, 0.075)
        ax.set_title(sym.replace("USDT", "/USDT"))
        ax.set_xlabel(r"$\sigma_{\hat{\delta}}/\sigma_{\delta}$ (log scale)")
        ax.text(0.0002, 0.071, "beats the\nrandom walk", fontsize=7, color="#1b7a55", va="top")
        ax.text(0.22, 0.066, r"$\rho = \frac{1}{2}\,\sigma_{\hat\delta}/\sigma_\delta$", fontsize=7, color="#555555", ha="left")
    axes[0].set_ylabel(r"$\rho$ (predicted vs realized)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    os.makedirs(os.path.join(art, "figures"), exist_ok=True)
    fig.savefig(os.path.join(art, "figures", "fig_skill_bet.pdf"), bbox_inches="tight")


def manchetes(df):
    print("condicao rho (media zero) satisfeita:", int(df.cond_rho.sum()), "de", len(df), "| exata:", int(df.cond_exact.sum()))
    print("U<1:", int((df.U < 1).sum()), "| DM vitoria sig:", int(((df.dm < 0) & (df.dm_p < 0.05)).sum()), "| DM derrota sig:", int(((df.dm > 0) & (df.dm_p < 0.05)).sum()))
    print("DA p<0.05:", int((df.da_p < 0.05).sum()), "| DA min/max: %.3f %.3f" % (df.da.min(), df.da.max()))
    print("PT: indefinido", int(df.pt.isna().sum()), "| positivo sig", int(((df.pt > 0) & (df.pt_p < 0.05)).sum()), "| negativo sig", int(((df.pt < 0) & (df.pt_p < 0.05)).sum()))
    print("cond_rho por grupo:", df.groupby(["norm"]).cond_rho.sum().to_dict(), "| U<1 por norm:", df.assign(w=df.U < 1).groupby("norm").w.sum().to_dict())
    print("rho min/max: %.3f %.3f" % (df.rho.min(), df.rho.max()), "| r2 modelo min: %.5f" % df.r2.min())
    print("zero == RW por norm:", df.groupby("norm").zero_eq_rw.mean().to_dict())
    t = df.groupby(["model", "norm", "symbol"]).agg(U=("U", "median"), Umin=("U", "min"), Umax=("U", "max"), rho=("rho", "median"),
                                                    bet=("bet", "median"), sd=("sd_ratio", "median"), da=("da", "median"), dm=("dm", "median"))
    print(t.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--grid-root", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "grid"))
    a = ap.parse_args()
    tab_papers(a.art)
    df = tab_pipelines(a.art, a.grid_root)
    tab_pipeline_table(df, a.art)
    fig_skill_bet(df, a.art)
    manchetes(df)


if __name__ == "__main__":
    main()
