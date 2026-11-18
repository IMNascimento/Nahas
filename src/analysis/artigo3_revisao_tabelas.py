#!/usr/bin/env python
"""
Tabelas e figura da revisao do artigo 3 a partir de results/artigo3_revisao/
(metodos.csv, dm_persistencia.csv, rolling_cov.npz), escritas por artigo3_revisao.py.

    python analysis/artigo3_revisao_tabelas.py --res results/artigo3_revisao --out <pasta>

Escreve tables/tab4_aci.tex (substitui a antiga: inclui interval score com intervalos infinitos
limitados), tables/tab7_methods.tex, tab8_conditional.tex, tab9_aci_grid.tex e
figures/fig4_rolling_coverage.pdf; imprime as manchetes.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
AL = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL", "BNBUSDT": "BNB"}
NL = {"global": "Global Z-score", "window": "Window Z-score", "anchored": "Anchored"}
GRUPOS = [
    ("Static split, calibration = validation", [("split_raw", "Split (raw)"), ("lsc", "Locally scaled"),
                                                 ("mondrian_lsc", "Locally scaled, Mondrian by tercile")]),
    ("Rolling calibration (last 1000 h)", [("split_raw_roll", "Split (raw)"), ("lsc_roll", "Locally scaled")]),
    ("Online adaptation", [("aci_raw_exp_g0.005", "ACI raw, expanding"), ("aci_raw_w1000_g0.005", "ACI raw, 1000 h"),
                           ("aci_lsc_exp_g0.005", "ACI scaled, expanding"), ("agaci_raw", "AgACI raw"),
                           ("agaci_lsc", "AgACI scaled"), ("dtaci_raw", "DtACI raw"), ("dtaci_lsc", "DtACI scaled")]),
    ("Volatility models", [("garch_t", "GARCH(1,1)-$t$"), ("fhs", "Filtered historical simulation"),
                           ("lsc_garch", "Split with GARCH scale"), ("qr", "Linear quantile regression")]),
]
LBL = {k: v for _, g in GRUPOS for k, v in g}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
                     "legend.frameon": False, "figure.dpi": 150})


def escreve(path, linhas):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


def marca(r):
    """seta se o DM do IS horario contra o split localmente escalado e significativo a 5%."""
    if not np.isfinite(r.get("dm_vs_lsc_p", np.nan)) or r["dm_vs_lsc_p"] >= 0.05:
        return ""
    return "$^{\\downarrow}$" if r["dm_vs_lsc"] < 0 else "$^{\\uparrow}$"


def tab7(d, out):
    x = d[(d.model == "persistence") & (d.alpha == 0.10)].set_index(["construction", "symbol"])
    head = "Construction & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{AL[a]}}}" for a in ASSETS) + " & Kupiec \\\\"
    cm = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(4))
    sub = " & " + " & ".join("Cov. & IS" for _ in ASSETS) + " & rej. \\\\"
    rows = []
    for gi, (gt, itens) in enumerate(GRUPOS):
        if gi:
            rows.append("\\midrule")
        rows.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{gt}}}}} \\\\")
        for k, lab in itens:
            cel, rej = [], 0
            for a in ASSETS:
                r = x.loc[(k, a)]
                cel += [f"{r.coverage:.3f}", f"{r['is']:.2f}{marca(r)}"]
                rej += int(r.kupiec_p < 0.05)
            rows.append(f"\\quad {lab} & " + " & ".join(cel) + f" & {rej}/4 \\\\")
    escreve(out, ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
                  "\\caption{Interval constructions around the persistence forecast, $H = 1$, $\\alpha = 0.10$. "
                  "IS is the interval score in percent of the price at the origin. Arrows mark a Diebold--Mariano test "
                  "on the hourly interval score against the static locally scaled interval significant at 5\\% "
                  "($\\downarrow$ lower, $\\uparrow$ higher). ``Kupiec rej.'' counts the assets on which the "
                  "unconditional coverage test rejects the nominal level at 5\\%. Infinite ACI intervals are capped at "
                  "the largest score of the current calibration set.}",
                  "\\label{tab:methods}", "\\begin{tabular}{lrrrrrrrrr}", "\\toprule", head, cm, sub, "\\midrule",
                  *rows, "\\bottomrule", "\\end{tabular}", "\\end{table*}"])


def tab8(d, out):
    ks = ["split_raw", "lsc", "lsc_roll", "aci_raw_w1000_g0.005", "aci_lsc_exp_g0.005", "agaci_raw", "dtaci_raw",
          "garch_t", "fhs", "qr"]
    x = d[(d.model == "persistence") & (d.alpha == 0.10) & d.construction.isin(ks)]
    rot = {**LBL, "split_raw": "Split (raw), static", "lsc": "Locally scaled, static",
           "lsc_roll": "Locally scaled, rolling 1000 h"}
    rows = []
    for k in ks:
        g = x[x.construction == k]
        rows.append(f"{rot[k]} & {int((g.kupiec_p < 0.05).sum())}/4 & {int((g.chr_ind_p < 0.05).sum())}/4 & "
                    f"{g.p_miss_after_miss.mean():.2f} & {g.gap_futvol.mean():.3f} & {g.gap_session.mean():.3f} & "
                    f"{g.gap_weekend.mean():.3f} & {g.cov_bigmove.mean():.2f} \\\\")
    escreve(out, ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
                  "\\caption{Calibration tests and conditional coverage on variables that the normalization scale does "
                  "not use, around the persistence forecast, $H = 1$, $\\alpha = 0.10$, averaged over the four assets. "
                  "Kupiec and Christoffersen columns count rejections at 5\\%; $P(\\text{miss}\\mid\\text{miss})$ is "
                  "the probability of a miss in the hour after a miss (nominal 0.10 under independence). Gaps are the "
                  "maximum minus the minimum coverage across the terciles of the realized volatility of the next 24 "
                  "hours (ex post), across the three eight-hour UTC sessions, and between weekdays and weekends. The "
                  "last column is the coverage of the hours whose return exceeds three times the 96-hour volatility.}",
                  "\\label{tab:conditional}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{lrrrrrrr}", "\\toprule",
                  "Construction & Kupiec & Christoffersen & $P(\\text{miss}\\mid\\text{miss})$ & Gap, ex post vol & "
                  "Gap, session & Gap, weekend & Cov., $|r| > 3\\sigma$ \\\\", "\\midrule", *rows, "\\bottomrule",
                  "\\end{tabular}", "}", "\\end{table*}"])


def tab4(d, out):
    x = d[(d.model == "lstm") & (d.alpha == 0.10)].set_index(["symbol", "norm", "construction"])
    rows = []
    for i, a in enumerate(ASSETS):
        if i:
            rows.append("\\midrule")
        for j, n in enumerate(["global", "window", "anchored"]):
            l, e, w, s = (x.loc[(a, n, c)] for c in ("lsc", "aci_raw_exp_g0.005", "aci_raw_w1000_g0.005", "aci_lsc_exp_g0.005"))
            pre = f"\\multirow{{3}}{{*}}{{{AL[a]}}}" if j == 0 else ""
            rows.append(f"{pre} & {NL[n]} & {l.coverage:.3f} & {l['is']:.2f} & {e.coverage:.3f} & {e['is']:.2f} & "
                        f"{int(e.n_inf)} & {w.coverage:.3f} & {w['is']:.2f} & {int(w.n_inf)} & {s.coverage:.3f} & "
                        f"{s['is']:.2f} & {int(s.n_inf)} \\\\")
    escreve(out, ["\\begin{table*}[t]", "\\centering", "\\footnotesize",
                  "\\caption{Adaptive conformal inference ($\\gamma = 0.005$) on the raw and on the locally scaled score, "
                  "LSTM backbone, $H = 1$, $\\alpha = 0.10$, against the static locally scaled interval. ``Expanding'' "
                  "recomputes the quantile over the calibration set and all test scores seen so far, as in the original "
                  "procedure; ``1000 h'' over the last 1000 scores. ``Cap h'' counts the hours in which $\\alpha_t \\leq 0$ "
                  "and the quantile would be infinite; the interval is then capped at the largest score of the current "
                  "set, so that the interval score (IS, percent of price) is finite.}",
                  "\\label{tab:aci}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llrrrrrrrrrrr}", "\\toprule",
                  "Asset & Normalization & \\multicolumn{2}{c}{Locally scaled} & \\multicolumn{3}{c}{ACI raw, expanding} & "
                  "\\multicolumn{3}{c}{ACI raw, 1000 h} & \\multicolumn{3}{c}{ACI scaled, expanding} \\\\",
                  "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}",
                  " & & Cov. & IS & Cov. & IS & Cap h & Cov. & IS & Cap h & Cov. & IS & Cap h \\\\", "\\midrule", *rows,
                  "\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"])


def tab9(d, out):
    x = d[(d.model == "persistence") & (d.alpha == 0.10)]
    ref = x[x.construction == "lsc"].set_index("symbol")["is"]
    gam = (0.005, 0.01, 0.05)
    rows = []
    for jan, lab in (("exp", "Expanding"), ("w500", "500 h"), ("w1000", "1000 h"), ("w2000", "2000 h")):
        cel = []
        for sc in ("raw", "lsc"):
            for g in gam:
                gg = x[x.construction == f"aci_{sc}_{jan}_g{g}"].set_index("symbol")
                cel.append(f"{(gg['is'] / ref).mean():.3f} ({int(gg.n_inf.sum())})")
        rows.append(f"{lab} & " + " & ".join(cel) + " \\\\")
    escreve(out, ["\\begin{table}[t]", "\\centering", "\\footnotesize",
                  "\\caption{Sensitivity of adaptive conformal inference to the calibration window and to the step size "
                  "$\\gamma$, around the persistence forecast, $H = 1$, $\\alpha = 0.10$: interval score relative to the "
                  "static locally scaled interval, averaged over the four assets, with the total number of capped "
                  "(infinite) hours in parentheses.}",
                  "\\label{tab:aci_grid}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{lrrrrrr}", "\\toprule",
                  "Window & \\multicolumn{3}{c}{Raw score} & \\multicolumn{3}{c}{Locally scaled score} \\\\",
                  "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
                  " & " + " & ".join(f"$\\gamma={g}$" for g in gam) * 1 + " & " + " & ".join(f"$\\gamma={g}$" for g in gam) + " \\\\",
                  "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "}", "\\end{table}"])


def fig4(npz, out):
    z = np.load(npz)
    series = [("split_raw", "Split (raw)", "#2a78d6"), ("lsc", "Locally scaled", "#eb6834"),
              ("lsc_roll", "Locally scaled, rolling", "#eda100"), ("aci_raw_w1000_g0.005", "ACI raw, 1000 h", "#1baf7a"),
              ("fhs", "FHS", "#7a5af5")]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey=True)
    for ax, a in zip(axs.ravel(), ASSETS):
        ts = pd.to_datetime(z[f"{a}__ts"])
        for k, lab, c in series:
            ax.plot(ts, z[f"{a}__{k}"], color=c, lw=1.1, label=lab)
        ax.axhline(0.90, color="#555555", lw=0.8, ls="--")
        ax.set_title(AL[a], fontsize=9)
        ax.set_ylim(0.3, 1.0)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
    axs[0, 0].set_ylabel("Coverage, last 720 h"); axs[1, 0].set_ylabel("Coverage, last 720 h")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, bbox_inches="tight")


def manchetes(d, dmp):
    x = d[(d.model == "persistence") & (d.alpha == 0.10)].set_index(["construction", "symbol"])
    ref = x.loc["lsc"]["is"]
    print("IS relativo ao lsc (persistencia, alpha 0.10):")
    for k in LBL:
        r = (x.loc[k]["is"] / ref)
        print(f"  {k:24s} {r.min():.3f}-{r.max():.3f}  cov {x.loc[k].coverage.min():.3f}-{x.loc[k].coverage.max():.3f}"
              f"  dm {x.loc[k].get('dm_vs_lsc', pd.Series([np.nan])).min():.2f}..{x.loc[k].get('dm_vs_lsc', pd.Series([np.nan])).max():.2f}")
    print(dmp.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    d = pd.read_csv(os.path.join(a.res, "metodos.csv"))
    dmp = pd.read_csv(os.path.join(a.res, "dm_persistencia.csv"))
    tab4(d, os.path.join(a.out, "tables", "tab4_aci.tex"))
    tab7(d, os.path.join(a.out, "tables", "tab7_methods.tex"))
    tab8(d, os.path.join(a.out, "tables", "tab8_conditional.tex"))
    tab9(d, os.path.join(a.out, "tables", "tab9_aci_grid.tex"))
    fig4(os.path.join(a.res, "rolling_cov.npz"), os.path.join(a.out, "figures", "fig4_rolling_coverage.pdf"))
    manchetes(d, dmp)


if __name__ == "__main__":
    main()
