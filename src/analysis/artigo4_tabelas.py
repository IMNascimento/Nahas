#!/usr/bin/env python
"""
Artigo 4 — tabelas (.tex) e figuras (.pdf) a partir de results/artigo4/*.csv
(gerados por analysis/artigo4_anova.py; p por permutacao vem de --perm, se existir).

    python analysis/artigo4_tabelas.py --res results/artigo4 [--perm results/artigo4_perm] --out <pasta do artigo>

Escreve <out>/tables/*.tex e <out>/figures/*.pdf e imprime as manchetes usadas no texto.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.artigo1_tabelas import (ASSET, ASSETS, COLORS, MODEL, MODELS, NORM, NORMS,  # noqa: E402
                                      fnum, plt, sci, tabela)

TERM = {"norm": "Normalization", "arch": "Architecture", "L": "Window length $L$", "asset": "Asset", "seed": "Seed",
        "norm:arch": "Norm.\\,$\\times$\\,arch.", "norm:L": "Norm.\\,$\\times$\\,$L$", "norm:asset": "Norm.\\,$\\times$\\,asset",
        "arch:L": "Arch.\\,$\\times$\\,$L$", "arch:asset": "Arch.\\,$\\times$\\,asset", "L:asset": "$L$\\,$\\times$\\,asset"}
ARCH_COLOR = {"lstm": "#2a78d6", "transformer": "#eb6834", "linear": "#1baf7a"}
ARCH_MARK = {"lstm": "o", "transformer": "s", "linear": "^"}


def pval(p, perm=False):
    if p is None or not np.isfinite(p):
        return "--"
    if perm and p <= 1e-3 + 1e-12:
        return "$\\le$0.001"   # menor p atingivel com 999 permutacoes
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def share_sem_ativo(an):
    """Parcela da soma de quadrados total sem o efeito principal do ativo (nivel de preco)."""
    ss_res = an["residual_ss"].iloc[0]
    tot = an["ss"].sum() + ss_res - an.loc[an.term == "asset", "ss"].sum()
    s = {r.term: (np.nan if r.term == "asset" else r.ss / tot) for r in an.itertuples()}
    s["Residual"] = ss_res / tot
    return s


# ---------------------------------------------------------------- tabelas
def tab_anova(an, out, fl=None, ra=None, og=None):
    """fl: anova_fl.csv (p Freedman-Lane); ra: anova_random_asset.csv (ativo aleatorio);
    og: ANOVA de log U com omega2 generalizado (anova_logU_omegaG.csv). Sem eles, a tabela antiga."""
    sh = share_sem_ativo(an)
    rows = []
    rev = fl is not None
    fl = fl.set_index("term") if rev else None
    ra = ra.set_index("term") if ra is not None else None
    og = og.set_index("term") if og is not None else None
    for r in an.itertuples():
        base = f"{TERM.get(r.term, r.term)} & {int(r.df)} & {r.ss:.2f} & {sci(r.F) if r.F >= 1e4 else fnum(r.F, 1)} & {pval(r.p)} & "
        if rev:
            pfl = fl.loc[r.term, "p_fl"] if r.term in fl.index else np.nan
            pfl_s = "$<$0.001" if np.isfinite(pfl) and pfl < 1e-3 else pval(pfl)
            if ra is not None and r.term in ra.index:
                q = ra.loc[r.term]
                fr = f"{fnum(q.F, 1)} ({int(q.df)},\\,{int(q.df_den)})"
            else:
                fr = "--"
            ogv = fnum(og.loc[r.term, "omega2_G"], 3) if og is not None and r.term in og.index else "--"
            rows.append(base + f"{pfl_s} & {fr} & {fnum(r.omega2, 4)} & {ogv} & {'--' if r.term == 'asset' else fnum(100 * sh[r.term], 1)} \\\\")
        else:
            rows.append(base + f"{pval(r.p_perm, perm=True)} & {fnum(r.eta2p)} & {fnum(r.omega2, 4)} & {'--' if r.term == 'asset' else fnum(100 * sh[r.term], 1)} \\\\")
    if rev:
        rows.append(f"Residual & {int(an.residual_df.iloc[0])} & {an.residual_ss.iloc[0]:.2f} & & & & & & & {fnum(100 * sh['Residual'], 1)} \\\\")
        tabela(rows, "Term & df & SS & $F$ & $p$ & $p_{\\mathrm{FL}}$ & $F_{\\mathrm{asset\\,rand.}}$ (df) & $\\omega^2$ & $\\omega^2_G$ ($\\log U$) & \\% SS w/o asset",
               "Analysis of variance of the log test RMSE over the 1200 cells of the $H=1$ design (type II sums of squares; seed as a fixed block). "
               "Terms ordered by $\\omega^2$. $p_{\\mathrm{FL}}$: Freedman--Lane permutation $p$ (4999 permutations of the residuals of the reduced model; the smallest attainable value is 0.0002). "
               "$F_{\\mathrm{asset\\,rand.}}$: the term tested against its interaction with the asset, which treats the asset as a random factor (fitted in the full four-way factorial; "
               "numerator and denominator degrees of freedom in parentheses; all $p<0.002$). $\\omega^2_G$: generalized omega squared of \\citet{OlejnikAlgina2003} on $\\log U$, "
               "with asset and seed as measured factors. Last column: share of the sum of squares once the asset main effect, which is the price level of each pair, is removed.",
               "tab:anova", out, "lrrrrrcrrr", size="scriptsize")
        return
    rows.append(f"Residual & {int(an.residual_df.iloc[0])} & {an.residual_ss.iloc[0]:.2f} & & & & & & {fnum(100 * sh['Residual'], 1)} \\\\")
    tabela(rows, "Term & df & SS & $F$ & $p$ & $p_{\\mathrm{perm}}$ & $\\eta^2_p$ & $\\omega^2$ & \\% SS w/o asset",
           "Analysis of variance of the log test RMSE over the 1200 cells of the $H=1$ design (type II sums of squares; seed as a fixed block). "
           "Terms ordered by $\\omega^2$; $p_{\\mathrm{perm}}$ from 999 permutations of the labels of the term within strata of the other factors (not computed for the seed, which is the blocking factor). The last column is the share of the sum of squares once the asset main effect, which is the price level "
           "of each pair, is removed.",
           "tab:anova", out, "lrrrrrrrr")


def tab_u(cells, out):
    rows = []
    for n in NORMS:
        cols = []
        for m in MODELS:
            g = cells[(cells.norm == n) & (cells.arch == m)].U
            cols.append(f"{g.median():.3f} & [{g.min():.3f}, {g.max():.3f}]")
        rows.append(f"{NORM[n]} & " + " & ".join(cols) + " \\\\")
    tabela(rows, "& \\multicolumn{2}{c}{LSTM} & \\multicolumn{2}{c}{Transformer} & \\multicolumn{2}{c}{Linear} \\\\\n"
                 "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\nNormalization & median & range & median & range & median & range",
           "Theil's $U$ (test RMSE over the RMSE of persistence) by normalization and architecture, over the 80 cells of each pair "
           "(4 assets $\\times$ 4 window lengths $\\times$ 5 seeds).", "tab:u", out, "lrcrcrc")


def tab_ratios(r, out):
    rows = []
    for pair, lab in [("lstm/transformer", "LSTM / Transformer"), ("lstm/linear", "LSTM / Linear"), ("transformer/linear", "Transformer / Linear")]:
        for i, n in enumerate(NORMS):
            g = r[(r.pair == pair) & (r.norm == n)]
            at96 = [fnum(g[(g.asset == a) & (g.L == 96)]["mean"].iloc[0]) for a in ASSETS]
            rng = f"[{g['mean'].min():.2f}, {g['mean'].max():.2f}]"
            rows.append(f"{lab if i == 0 else ''} & {NORM[n]} & " + " & ".join(at96) + f" & {rng} \\\\")
        rows.append("\\addlinespace")
    rows = rows[:-1]
    tabela(rows, "Pair & Normalization & " + " & ".join(ASSET[a] for a in ASSETS) + " & all $L$, assets",
           "Ratio of test RMSE between architectures, by normalization. Asset columns: mean over the five seeds at $L=96$. "
           "Last column: range of the seed means over the 16 combinations of asset and window length.", "tab:ratios", out, "llrrrrc")


def tab_tukey(tk, out):
    rows = []
    for m in MODELS:
        g = tk[tk.arch == m]
        for i, r in enumerate(g.itertuples()):
            rows.append(f"{MODEL[m] if i == 0 else ''} & {NORM[r.group1]} -- {NORM[r.group2]} & {r.meandiff:+.3f} & "
                        f"[{r.lower:+.3f}, {r.upper:+.3f}] & {pval(r._5)} \\\\")
        rows.append("\\addlinespace")
    rows = rows[:-1]
    tabela(rows, "Architecture & Pair (second minus first) & $\\Delta \\log U$ & 95\\% CI & $p_{\\mathrm{adj}}$",
           "Tukey honest significant differences between normalizations within each architecture, on $\\log U$ "
           "(80 cells per normalization and architecture).", "tab:tukey", out, "llrcr", size="scriptsize")


def tab_h24(an1, an24, out):
    s1, s24 = share_sem_ativo(an1), share_sem_ativo(an24)
    a1, a24 = an1.set_index("term"), an24.set_index("term")
    rows = []
    for t in [t for t in an24.term if t != "asset"] + ["Residual"]:
        if t == "Residual":
            rows.append(f"Residual & & {fnum(100 * s1[t], 1)} & & {fnum(100 * s24[t], 1)} \\\\")
            continue
        rows.append(f"{TERM.get(t, t)} & {fnum(a1.loc[t, 'omega2'], 4)} & {fnum(100 * s1[t], 1)} & {fnum(a24.loc[t, 'omega2'], 4)} & {fnum(100 * s24[t], 1)} \\\\")
    tabela(rows, "& \\multicolumn{2}{c}{$H=1$ (all $L$)} & \\multicolumn{2}{c}{$H=24$ ($L=96$)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
                 "Term & $\\omega^2$ & \\% SS w/o asset & $\\omega^2$ & \\% SS w/o asset",
           "Variance decomposition of the $H=24$ replicate (300 cells: 5 normalizations $\\times$ 3 architectures $\\times$ 5 seeds $\\times$ 4 assets at $L=96$) "
           "next to the $H=1$ design, for the terms they share. Terms involving $L$ are absent from the replicate and their share is pooled into its residual.",
           "tab:h24", out, "lrrrr")


def tab_ablations(ab, out):
    rows = []
    hyp = {"A1": "H1: $\\Delta$ up", "A2": "H3: $\\Delta$ unchanged", "A3": "H2: $\\Delta$ down"}
    name = {"A1": "A1 Transformer, no LayerNorm", "A2": "A2 Transformer + pos. enc.", "A3": "A3 LSTM + LayerNorm"}
    for r in ab.itertuples():
        rows.append(f"{name[r.ablation]} & {ASSET[r.asset]} & {r.delta_ref_mean:.3f} & {r.delta_abl_mean:.3f} & {r.diff_mean:+.3f} & "
                    f"{r.t:+.2f} & {pval(r.p)} & {pval(getattr(r, 'p_holm', np.nan))} & {r.n_sign_up}/{r.n_sign_down} & {hyp[r.ablation]} \\\\")
    tabela(rows, "Ablation & Asset & $\\bar\\Delta$ ref. & $\\bar\\Delta$ abl. & diff. & $t_4$ & $p$ & $p_{\\mathrm{Holm}}$ & up/down & Hypothesis",
           "Degradation under global scaling, $\\Delta = \\log \\mathrm{RMSE}_{\\mathrm{global}} - \\log \\mathrm{RMSE}_{\\mathrm{window\\,Z}}$, "
           "for the unmodified architecture (ref.) and the ablation (abl.), mean over five seeds at $L=96$, $H=1$; paired $t$ test across seeds and "
           "Holm correction over the six comparisons; number of seeds on which the ablation raised/lowered $\\Delta$.", "tab:ablations", out, "llrrrrrrcl")


def tab_paired(pr, out):
    """Wilcoxon pareado entre normalizacoes dentro de cada arquitetura (log U), Holm por arquitetura."""
    rows = []
    for m in MODELS:
        g = pr[pr.arch == m]
        for i, r in enumerate(g.itertuples()):
            rows.append(f"{MODEL[m] if i == 0 else ''} & {NORM[r.a]} -- {NORM[r.b]} & {r.median_diff:+.3f} & {r.n_a_better}/{r.n} & {pval(r.p_holm)} \\\\")
        rows.append("\\addlinespace")
    rows = rows[:-1]
    tabela(rows, "Architecture & Pair (first minus second) & median $\\Delta \\log U$ & first better & $p_{\\mathrm{Holm}}$",
           "Paired comparisons between normalizations within each architecture, on $\\log U$. Each pair of cells shares seed, window length and asset "
           "(80 pairs); Wilcoxon signed-rank test, Holm correction over the ten comparisons of each architecture.", "tab:paired", out, "llrrr", size="scriptsize")


def tab_dm(dm, out):
    rows = []
    for n in NORMS:
        for i, m in enumerate(MODELS):
            r = dm[(dm.norm == n) & (dm.arch == m)].iloc[0]
            rows.append(f"{NORM[n] if i == 0 else ''} & {MODEL[m]} & {int(r.n_U_lt_1)} & {int(r.n_better_p05)} & {int(r.n_worse_p05)} & {int(r.n_worse_holm)} & "
                        f"{r.da_median:.3f} & [{r.da_min:.3f}, {r.da_max:.3f}] \\\\")
        rows.append("\\addlinespace")
    rows = rows[:-1]
    tabela(rows, "Normalization & Architecture & $U<1$ & better & worse & worse (Holm) & DA median & DA range",
           "Comparison of each cell with persistence (80 cells per row). $U<1$: cells with lower RMSE than persistence. Better/worse: Diebold--Mariano test "
           "with the Harvey--Leybourne--Newbold correction, $p<0.05$; worse (Holm): after Holm correction over the 1200 cells (no cell is better after correction). "
           "DA: directional accuracy of the forecast change.", "tab:dm", out, "llrrrrrc", size="scriptsize")


def tab_ols(ol, out):
    rows = []
    for a in ASSETS:
        g = ol[ol.asset == a].sort_values("L")
        for i, r in enumerate(g.itertuples()):
            rows.append(f"{ASSET[a] if i == 0 else ''} & {int(r.L)} & {r.U_ols:.3f} & {r.U_sgd_median:.3f} & [{r.U_sgd_min:.3f}, {r.U_sgd_max:.3f}] \\\\")
        rows.append("\\addlinespace")
    rows = rows[:-1]
    tabela(rows, "Asset & $L$ & $U$ least squares & $U$ trained, median & trained, range",
           "Linear backbone under global standardization: closed-form least squares on the same windows, split and embargo, against the five trained runs "
           "(Adam, early stopping). Ordinary least squares is invariant to an affine rescaling of inputs and target, so its solution is the same under any global scaler.",
           "tab:ols", out, "lrrrc", size="scriptsize")


# ---------------------------------------------------------------- figuras
def fig_omega(an, out):
    sh = share_sem_ativo(an)
    terms = [t for t in an.term if t != "asset"] + ["Residual"]
    v = [100 * sh[t] for t in terms]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    y = np.arange(len(terms))[::-1]
    ax.barh(y, v, color=["#2a78d6" if t not in ("seed", "Residual") else "#9a9a9a" for t in terms], height=0.6)
    for yi, vi in zip(y, v):
        ax.text(vi + 0.8, yi, f"{vi:.1f}", va="center", fontsize=7, color="#333333")
    lab = {k: v.replace("$", "").replace("\\,", " ").replace("\\times", "×").replace("L", "L") for k, v in TERM.items()}
    ax.set_yticks(y)
    ax.set_yticklabels([lab.get(t, t) for t in terms], fontsize=7)
    ax.set_xlabel("% of SS (asset level removed)")
    ax.set_xlim(0, max(v) * 1.15)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_interaction(cells, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    x = np.arange(len(NORMS))
    for j, m in enumerate(MODELS):
        g = cells[cells.arch == m].groupby(["norm", "seed"])["log_U"].mean().reset_index()
        s = g.groupby("norm")["log_U"].agg(["mean", "min", "max"]).reindex(NORMS)
        ax.errorbar(x + (j - 1) * 0.12, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]], marker=ARCH_MARK[m], ms=4,
                    lw=1.2, capsize=2, color=ARCH_COLOR[m], label=MODEL[m])
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_ylim(-0.01, 4)
    ax.set_yticks([0, 0.05, 0.1, 0.3, 1, 3])
    ax.set_yticklabels(["0", "0.05", "0.1", "0.3", "1", "3"])
    ax.set_xticks(x)
    ax.set_xticklabels(["Glob. Z", "Win. Z", "Win. MM", "Anch.", "EvoMSN"], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("mean $\\log U$ (symlog)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_L(cells, out):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
    Ls = sorted(cells.L.unique())
    for ax, a in zip(axes, ASSETS):
        for n in NORMS:
            g = cells[(cells.asset == a) & (cells.norm == n)]
            s = g.groupby("L")["log_U"].mean().reindex(Ls)
            ax.plot(range(len(Ls)), s.values, marker="o", ms=3, lw=1.2, color=COLORS[n], label=NORM[n])
        ax.set_xticks(range(len(Ls)))
        ax.set_xticklabels(Ls)
        ax.set_xlabel("$L$ (hours)")
        ax.set_title(ASSET[a], fontsize=9)
        ax.set_yscale("symlog", linthresh=0.05)
        ax.set_yticks([0, 0.05, 0.1, 0.2, 0.5, 1, 2])
        ax.set_yticklabels(["0", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    axes[0].set_ylabel("mean $\\log U$ (symlog)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_ablations(ab, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    tit = {"A1": "A1: Transformer, no LayerNorm", "A2": "A2: Transformer + pos. enc.", "A3": "A3: LSTM + LayerNorm"}
    for ax, k in zip(axes, ["A1", "A2", "A3"]):
        for r in ab[ab.ablation == k].itertuples():
            ref = [float(v) for v in r.delta_ref_per_seed.split(";")]
            abl = [float(v) for v in r.delta_abl_per_seed.split(";")]
            off = -0.08 if r.asset == "BTCUSDT" else 0.08
            for a_, b_ in zip(ref, abl):
                ax.plot([0 + off, 1 + off], [a_, b_], color="#2a78d6" if r.asset == "BTCUSDT" else "#eb6834", lw=0.8, marker="o", ms=3, alpha=0.9)
            ax.plot([], [], color="#2a78d6" if r.asset == "BTCUSDT" else "#eb6834", marker="o", ms=3, label=ASSET[r.asset])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["reference", "ablation"])
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(tit[k], fontsize=8)
    axes[0].set_ylabel("$\\Delta$ (global vs window Z)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- manchetes
def manchetes(cells, an, anU, vc, r, ab, an24, comp):
    sh, sh24 = share_sem_ativo(an), share_sem_ativo(an24)
    print("== manchetes")
    print("celulas", len(cells), "| % SS sem ativo:", {k: round(100 * v, 1) for k, v in sh.items() if np.isfinite(v)})
    print("omega2:", an.set_index("term").omega2.round(4).to_dict())
    print("H24 % SS sem ativo:", {k: round(100 * v, 1) for k, v in sh24.items() if np.isfinite(v)})
    print("varcomp:", vc.set_index("component").variance.to_dict())
    print("U mediano norm x arch:\n", cells.groupby(["norm", "arch"]).U.median().unstack().round(3))
    print("razoes (mediana das medias por semente, todos L/ativos):\n", r.groupby(["pair", "norm"])["mean"].median().unstack().round(3))
    print("U mediano por L e arch:\n", cells.groupby(["arch", "L"]).U.median().unstack().round(3))
    print("U mediano por L e norm:\n", cells.groupby(["norm", "L"]).U.median().unstack().round(3))
    print("ablacoes:\n", ab[["ablation", "asset", "delta_ref_mean", "delta_abl_mean", "diff_mean", "t", "p", "n_sign_up", "n_sign_down"]].round(3))
    print("compute:", comp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/artigo4")
    ap.add_argument("--perm", default=None, help="pasta com anova.csv/anova_H24.csv de uma rodada com --perms (traz p_perm)")
    ap.add_argument("--rev", default=None, help="pasta de artigo4_revisao.py (Freedman-Lane, ativo aleatorio, pareados, DM, OLS)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tdir, fdir = os.path.join(a.out, "tables"), os.path.join(a.out, "figures")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    rd = lambda n, base=a.res: pd.read_csv(os.path.join(base, n))  # noqa: E731
    cells, an, an24 = rd("cells.csv"), rd("anova.csv"), rd("anova_H24.csv")
    if a.perm and os.path.exists(os.path.join(a.perm, "anova.csv")):
        an, an24 = rd("anova.csv", a.perm), (rd("anova_H24.csv", a.perm) if os.path.exists(os.path.join(a.perm, "anova_H24.csv")) else an24)
    if "log_U" not in cells:
        cells["log_U"] = np.log(cells["U"])
    anU, vc, tk, r, ab = rd("anova_logU.csv"), rd("varcomp.csv"), rd("tukey.csv"), rd("ratios.csv"), rd("ablations.csv")
    rv = (lambda n: pd.read_csv(os.path.join(a.rev, n)) if a.rev and os.path.exists(os.path.join(a.rev, n)) else None)  # noqa: E731
    if rv("ablacoes_holm.csv") is not None:
        ab = rv("ablacoes_holm.csv")
    tab_anova(an, os.path.join(tdir, "tab_anova.tex"), fl=rv("anova_fl.csv"), ra=rv("anova_random_asset.csv"), og=rv("anova_logU_omegaG.csv"))
    if rv("pareados.csv") is not None:
        tab_paired(rv("pareados.csv"), os.path.join(tdir, "tab_paired.tex"))
    if rv("dm_da.csv") is not None:
        tab_dm(rv("dm_da.csv"), os.path.join(tdir, "tab_dm.tex"))
    if rv("ols_linear.csv") is not None:
        tab_ols(rv("ols_linear.csv"), os.path.join(tdir, "tab_ols.tex"))
    tab_u(cells, os.path.join(tdir, "tab_u.tex"))
    tab_ratios(r, os.path.join(tdir, "tab_ratios.tex"))
    tab_tukey(tk, os.path.join(tdir, "tab_tukey.tex"))
    tab_h24(an, an24, os.path.join(tdir, "tab_h24.tex"))
    tab_ablations(ab, os.path.join(tdir, "tab_ablations.tex"))
    fig_omega(an, os.path.join(fdir, "fig_omega.pdf"))
    fig_interaction(cells, os.path.join(fdir, "fig_interaction.pdf"))
    fig_L(cells, os.path.join(fdir, "fig_L.pdf"))
    fig_ablations(ab, os.path.join(fdir, "fig_ablations.pdf"))
    comp = {"h_por_run": (cells.groupby("arch").duration_s.mean() / 3600).round(2).to_dict(), "h_total_gpu_seq": round(cells.duration_s.sum() / 3600, 1)}
    if os.path.exists(os.path.join(a.res, "ablation_cells.csv")):
        comp["ablacoes_h_total"] = round(rd("ablation_cells.csv").duration_s.sum() / 3600, 1)
    manchetes(cells, an, anU, vc, r, ab, an24, comp)


if __name__ == "__main__":
    main()
