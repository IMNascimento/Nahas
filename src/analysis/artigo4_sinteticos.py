#!/usr/bin/env python
"""
Artigo 4 (revisao) — o desenho detecta sinal quando ele existe?

Le as grades sinteticas (series de analysis/gerar_sinteticos.py, mesma volatilidade GARCH(1,1)-t4 e
mesmos choques; so muda a dinamica de z = r/sigma):
  revisao_sintetico_H1                  3 series x {global, janela, ancorada} x {lstm, transformer, linear} x 3 sementes
  revisao_transformer_sintetico_ajuste  Transformer ancorado, SYNAR/SYNTAR, lr {1e-4, 1e-3} x dropout {0, 0.2} x 3 sementes
e results/sinteticos/<SYM>.csv (previsao oraculo E[p_{t+1}|F_t]).

Saidas (em --out): tables/tab_synthetic.tex, tables/tab_synthetic_anova.tex e, em --res, sinteticos_execucoes.csv.

Uso: python analysis/artigo4_sinteticos.py --results <.../src/results> --out <workdir overleaf> --res <dir csv>
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

SERIES = {"SYNRWUSDT": "SYN-RW", "SYNARUSDT": "SYN-AR", "SYNTARUSDT": "SYN-TAR"}
NORMS = ["Global Z", "Window Z", "Anchored"]
BACKS = {"lstm": "LSTM", "transformer": "Transformer", "linear": "Linear"}


def rotulo(norm: dict) -> str:
    if norm.get("strategy") == "global":
        return "Global Z"
    y = norm.get("y_mode")
    if y == "anchored":
        return "Anchored"
    if y == "zscore_target":
        return "Window Z"
    raise ValueError(f"normalizacao inesperada: {norm}")


def ler_grade(pasta: str) -> pd.DataFrame:
    linhas = []
    for f in sorted(glob.glob(os.path.join(pasta, "*", "metrics.json"))):
        d = os.path.dirname(f)
        h = json.load(open(glob.glob(os.path.join(d, "hiperparams", "*.json"))[0]))
        m = json.load(open(f))
        b = m["baselines"]
        dm = b["dm_model_vs_persistence"]
        sym = [s for s in SERIES if f"_{s}_" in os.path.basename(glob.glob(os.path.join(d, "csv", "results_SYN*.csv"))[0])][0]
        linhas.append(dict(run=os.path.basename(d), serie=sym, norm=rotulo(h["normalization"]),
                           modelo=h["model_type"].lower(), seed=h["seed"], lr=h["learning_rate"], dropout=h["dropout"],
                           U=b["model"]["rmse"] / b["persistence"]["rmse"], dm=dm["dm_stat"], p=dm["p_value"],
                           csv=glob.glob(os.path.join(d, "csv", "results_SYN*.csv"))[0]))
    return pd.DataFrame(linhas)


def u_oraculo(results: str, sym: str, csv_teste: str) -> float:
    """U do oraculo sobre as mesmas datas de teste da grade (alvo = preco gravado no banco)."""
    t = pd.read_csv(csv_teste, parse_dates=["timestamp"])
    s = pd.read_csv(os.path.join(results, "sinteticos", f"{sym}.csv"), parse_dates=["timestamp"]).set_index("timestamp")
    ant = t.timestamp - pd.Timedelta(hours=1)
    prev = s.oracle_next_close.reindex(ant).to_numpy()
    y = t.real_value.to_numpy()
    persist = np.r_[np.nan, y[:-1]]
    ok = ~np.isnan(prev) & ~np.isnan(persist)
    u = float(np.sqrt(np.mean((y[ok] - prev[ok]) ** 2) / np.mean((y[ok] - persist[ok]) ** 2)))
    return u, dm_hln((y[ok] - prev[ok]) ** 2 - (y[ok] - persist[ok]) ** 2)


def dm_hln(d: np.ndarray, lag: int = 11):
    """DM com Newey-West (lag 11, como a grade) e correcao de Harvey-Leybourne-Newbold, h=1."""
    from scipy import stats
    n = len(d)
    e = d - d.mean()
    g = [np.sum(e[k:] * e[:n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    st = d.mean() / np.sqrt(v / n) * np.sqrt((n - 1) / n)
    return float(st), float(2 * stats.t.sf(abs(st), n - 1))


def holm(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    adj = np.empty_like(p)
    acc = 0.0
    for i, k in enumerate(o):
        acc = max(acc, (len(p) - i) * p[k])
        adj[k] = min(1.0, acc)
    return adj


def anova(df: pd.DataFrame, fatores: list[str]) -> pd.DataFrame:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    d = df.assign(y=np.log(df.U))
    termos = " * ".join(f"C({f}, Sum)" for f in fatores)
    a = anova_lm(smf.ols(f"y ~ {termos}", data=d).fit(), typ=2)
    tot = a.sum_sq.sum()
    mse = a.loc["Residual", "sum_sq"] / a.loc["Residual", "df"]
    a["share"] = a.sum_sq / tot
    a["omega2"] = (a.sum_sq - a.df * mse) / (tot + mse)
    a.loc["Residual", "omega2"] = np.nan
    return a


def nome_termo(t: str) -> str:
    nomes = {"serie": "Series", "norm": "Normalization", "modelo": "Architecture"}
    partes = [p.split(",")[0].replace("C(", "") for p in t.split(":")]
    return " $\\times$ ".join(nomes[p] for p in partes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(a.res, exist_ok=True)

    g = ler_grade(os.path.join(a.results, "grid", "revisao_sintetico_H1"))
    aj = ler_grade(os.path.join(a.results, "grid", "revisao_transformer_sintetico_ajuste"))
    assert len(g) == 81, len(g)
    g["p_holm"] = holm(g.p.to_numpy())
    pd.concat([g.assign(grade="sintetico_H1"), aj.assign(grade="ajuste")]).drop(columns="csv").to_csv(
        os.path.join(a.res, "sinteticos_execucoes.csv"), index=False)

    orac_dm = {s: u_oraculo(a.results, s, g[g.serie == s].csv.iloc[0]) for s in SERIES}
    orac = {s: v[0] for s, v in orac_dm.items()}
    print("oraculo DM (stat, p):", {s: v[1] for s, v in orac_dm.items()})
    print("oraculo:", orac)

    # ---- tabela principal: U mediano [min, max] e DM
    def cel(q):
        u = q.U
        melhor = int(((q.p < 0.05) & (q.dm < 0)).sum())
        pior = int(((q.p < 0.05) & (q.dm > 0)).sum())
        return f"{u.median():.3f} [{u.min():.3f}, {u.max():.3f}] & {melhor}/{pior}"

    L = [r"\begin{table*}[t]", r"\centering", r"\scriptsize",
         r"\caption{Synthetic hourly series with known dynamics, run through the design of Section~\ref{sec:design} "
         r"($L = 96$, $H = 1$, same split, hyperparameters and seeds). The three series share the GARCH(1,1) volatility "
         r"with Student-$t_4$ innovations, the calendar and the shock path of the generator and differ only in the "
         r"dynamics of the standardized return $z_t = r_t/\sigma_t$: a martingale (SYN-RW), a linear AR(1) with "
         r"$\phi = 0.10$ (SYN-AR) and a threshold map with zero linear autocorrelation (SYN-TAR). Oracle: $U$ of the "
         r"conditional mean $E[p_{t+1}\mid\mathcal F_t]$ on the same test dates, the best attainable. Cells: median "
         r"$U$ over three seeds [min, max]; DM: runs significantly better / worse than persistence (Diebold--Mariano, "
         r"$p < 0.05$, unadjusted). Last rows: anchored Transformer with learning rate $10^{-4}$, the only change.}",
         r"\label{tab:synthetic}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrlrlrlr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{SYN-RW} & \multicolumn{2}{c}{SYN-AR} & \multicolumn{2}{c}{SYN-TAR} \\"
         r" \cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Normalization & Architecture & & $U$ & DM & $U$ & DM & $U$ & DM \\", r"\midrule",
         r"\multicolumn{3}{l}{Oracle ($p$ of DM against persistence)} & " + " & ".join(
             f"{orac[s]:.3f} & ($p = {orac_dm[s][1][1]:.3f}$)" for s in SERIES) + r" \\",
         r"\midrule"]
    for n in NORMS:
        for i, (mk, mn) in enumerate(BACKS.items()):
            celulas = " & ".join(cel(g[(g.norm == n) & (g.modelo == mk) & (g.serie == s)]) for s in SERIES)
            L.append(f"{n if i == 0 else ''} & {mn} & & {celulas} \\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\midrule"
    for dr in (0.0, 0.2):
        q = aj[(aj.lr == 1e-4) & (aj.dropout == dr)]
        cel_rw = "\\multicolumn{2}{c}{--}"
        celulas = " & ".join(cel(q[q.serie == s]) for s in ["SYNARUSDT", "SYNTARUSDT"])
        L.append(f"Anchored & Transformer & {'no dropout' if dr == 0 else 'dropout 0.2'} & {cel_rw} & {celulas} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    open(os.path.join(a.out, "tables", "tab_synthetic.tex"), "w").write("\n".join(L) + "\n")

    # ---- ANOVA do log U nos sinteticos (completo e sem global)
    a1 = anova(g, ["serie", "norm", "modelo"])
    a2 = anova(g[g.norm != "Global Z"], ["serie", "norm", "modelo"])
    print(a1[["df", "sum_sq", "share", "omega2", "PR(>F)"]].round(4))
    print(a2[["df", "sum_sq", "share", "omega2", "PR(>F)"]].round(4))
    T = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\caption{Decomposition of $\log U$ over the 81 synthetic runs (series $\times$ normalization $\times$ "
         r"architecture, three seeds as replicates), with all three normalizations and without global standardization. "
         r"Share: fraction of the total sum of squares; $\omega^2$ as in Table~\ref{tab:anova}.}",
         r"\label{tab:synthetic_anova}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{All normalizations} & \multicolumn{2}{c}{Without global} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Term & Share & $\omega^2$ & Share & $\omega^2$ \\", r"\midrule"]
    for t in a1.index:
        if t == "Residual":
            continue
        T.append(f"{nome_termo(t)} & {a1.loc[t, 'share']:.3f} & {a1.loc[t, 'omega2']:.3f} & "
                 f"{a2.loc[t, 'share']:.3f} & {a2.loc[t, 'omega2']:.3f} \\\\")
    T.append(f"Residual (seed) & {a1.loc['Residual', 'share']:.3f} & & {a2.loc['Residual', 'share']:.3f} & \\\\")
    T += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}"]
    open(os.path.join(a.out, "tables", "tab_synthetic_anova.tex"), "w").write("\n".join(T) + "\n")

    # ---- resumo para o texto
    print("\nU mediano por celula:")
    print(g.pivot_table(index=["norm", "modelo"], columns="serie", values="U", aggfunc="median").round(4))
    print("\nDM melhor (p<0.05, sem ajuste) por celula:")
    print(g.assign(m=(g.p < 0.05) & (g.dm < 0)).pivot_table(index=["norm", "modelo"], columns="serie", values="m", aggfunc="sum"))
    print("\nDM melhor apos Holm (81 testes):", int(((g.p_holm < 0.05) & (g.dm < 0)).sum()),
          g[(g.p_holm < 0.05) & (g.dm < 0)][["serie", "norm", "modelo", "U", "p_holm"]].to_string())
    print("\najuste Transformer:")
    print(aj.groupby(["serie", "lr", "dropout"]).agg(U_med=("U", "median"), U_min=("U", "min"), U_max=("U", "max"),
                                                     melhor=("p", lambda p: int(((p < 0.05) & (aj.loc[p.index, "dm"] < 0)).sum()))))
    aj_h = holm(aj.p.to_numpy())
    print("ajuste: melhor apos Holm (24):", int(((aj_h < 0.05) & (aj.dm < 0)).sum()))


if __name__ == "__main__":
    main()
