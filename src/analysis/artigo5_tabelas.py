#!/usr/bin/env python
"""
Artigo 5 — analise da simulacao de fluxo (results/streaming/artigo5_fluxo), tabelas (.tex) e figuras (.pdf).

    python analysis/artigo5_tabelas.py --grid results/streaming/artigo5_fluxo --res results/artigo5 --out <pasta do artigo>

Le summary.csv e, por simulacao, blocks.csv, events.json e predictions.csv. Escreve CSVs em --res,
<out>/tables/*.tex e <out>/figures/*.pdf, e imprime as manchetes usadas no texto.

Grid sintetico da revisao (series com sinal conhecido e quebra em 2024-01-01):
    python analysis/artigo5_tabelas.py --grid results/streaming/revisao_fluxo_sintetico --res results/artigo5_sintetico \
        --out <pasta> --eventos quebra
(sem tab_events; latencia medida a partir da data da quebra em SYN-BRK.)

Eventos de referencia para latencia: lista EVENTOS abaixo, fixada a partir do registro publico de
eventos de mercado antes de calcular qualquer latencia (nao foi escolhida olhando os alarmes).
A latencia e comparada com a de instantes de inicio sorteados ao acaso no mesmo periodo.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates            # noqa: E402
import matplotlib.ticker           # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from artigo1_tabelas import ASSET as _ASSET_REAL, MODEL, fnum, tabela  # noqa: E402

# rotulos dos ativos reais e das series sinteticas da revisao (analysis/gerar_sinteticos.py)
ASSET = {**_ASSET_REAL, "SYNRWUSDT": "SYN-RW", "SYNARUSDT": "SYN-AR", "SYNTARUSDT": "SYN-TAR", "SYNBRKUSDT": "SYN-BRK"}
ASSETS = list(_ASSET_REAL)          # redefinido em main() a partir do summary.csv
MODO_EVENTOS = "publicos"           # "publicos" (ativos reais) ou "quebra" (series sinteticas)
QUEBRA_SINTETICA = ("2024-01-01", "dynamics break (phi +0.25 to -0.25)")

MODELS = ["lstm", "transformer"]
POLICIES = ["A", "B", "C", "D", "E", "B_anch", "E_per"]
MAIN = ["A", "B", "C", "D", "E"]
POL = {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "B_anch": "B$_\\mathrm{anch}$", "E_per": "E$_\\mathrm{per}$"}
POL_TXT = {"A": "A (global, frozen)", "B": "B (global, periodic)", "C": "C (global, CUSUM)",
           "D": "D (anchored, frozen)", "E": "E (anchored, CUSUM)"}
# mesma paleta categorica validada dos outros artigos, em ordem fixa
PCOL = {"A": "#2a78d6", "B": "#1baf7a", "C": "#eb6834", "D": "#eda100", "E": "#7a5cc7"}
BLOCK_H = 720

# Eventos documentados de mercado (data UTC). Comuns aos quatro ativos, mais dois especificos do ETH.
EVENTOS_COMUNS = [
    ("2023-03-10", "SVB failure and USDC de-peg"),
    ("2023-06-05", "SEC lawsuits against Binance and Coinbase"),
    ("2023-10-23", "spot ETF expectation rally"),
    ("2024-01-10", "SEC approval of spot bitcoin ETFs"),
    ("2024-03-14", "BTC all-time high above 73k"),
    ("2024-04-20", "bitcoin halving"),
    ("2024-08-05", "global risk-off sell-off"),
    ("2024-11-05", "US presidential election"),
]
EVENTOS_ETH = [("2023-04-12", "Shapella upgrade"), ("2024-05-20", "spot ether ETF approval expected")]

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
                     "legend.frameon": False, "figure.dpi": 150})


def eventos(sym):
    if MODO_EVENTOS == "quebra":
        # verdade conhecida: so a serie com quebra tem evento; SYN-AR nao tem nenhum
        return [QUEBRA_SINTETICA] if sym == "SYNBRKUSDT" else []
    return EVENTOS_COMUNS + (EVENTOS_ETH if sym == "ETHUSDT" else [])


def km_mediana(dur, detectado):
    """Mediana de Kaplan-Meier do atraso ate o alarme; eventos sem alarme ate o fim da simulacao sao censurados."""
    dur = np.asarray(dur, float)
    det = np.asarray(detectado, bool)
    if len(dur) == 0:
        return np.nan
    S = 1.0
    for t in np.unique(dur[det]):
        em_risco = (dur >= t).sum()
        S *= 1.0 - ((dur == t) & det).sum() / em_risco
        if S <= 0.5:
            return float(t)
    return np.nan


def run_dir(grid, sym, model, pol, seed):
    return os.path.join(grid, f"{sym}_{model}_{pol}_{seed}")


# ---------------------------------------------------------------- carga
def carregar(grid):
    s = pd.read_csv(os.path.join(grid, "summary.csv"))
    n_seed = s.groupby(["symbol", "model", "policy"]).size()
    assert n_seed.nunique() == 1, f"numero de sementes desigual entre configuracoes: {n_seed.to_dict()}"
    blocos, alarmes = [], []
    for r in s.itertuples():
        d = run_dir(grid, r.symbol, r.model, r.policy, r.seed)
        b = pd.read_csv(os.path.join(d, "blocks.csv"))
        b = b.assign(symbol=r.symbol, model=r.model, policy=r.policy, seed=r.seed)
        blocos.append(b)
        ev = json.load(open(os.path.join(d, "events.json")))["events"]
        for e in ev:
            if e["type"] == "alarm":
                alarmes.append({"symbol": r.symbol, "model": r.model, "policy": r.policy, "seed": r.seed,
                                "t": int(e["t"]), "timestamp": pd.Timestamp(e["timestamp"])})
    blocos = pd.concat(blocos, ignore_index=True)
    blocos["start"] = pd.to_datetime(blocos["start"])
    blocos["end"] = pd.to_datetime(blocos["end"])
    return s, blocos, pd.DataFrame(alarmes)


# ---------------------------------------------------------------- analises
def resumo_politicas(s):
    g = s.groupby(["symbol", "model", "policy"])
    t = g.agg(U=("theil_u", "mean"), U_sd=("theil_u", "std"), dm=("dm_stat", "mean"),
              dm_sig_pior=("dm_p", lambda p: int(((p < 0.05)).sum())),
              retr=("n_retrain", "mean"), acc=("n_accepted", "mean"), gpu=("gpu_minutes", "mean"),
              alarms=("n_alarms", "mean"), h=("cusum_h", "mean"), arl0=("cusum_arl0", "mean")).reset_index()
    # DM: loss_model - loss_persistencia; positivo = pior que a persistencia
    pior = s.assign(pior=(s.dm_p < 0.05) & (s.dm_stat > 0), melhor=(s.dm_p < 0.05) & (s.dm_stat < 0))
    t = t.merge(pior.groupby(["symbol", "model", "policy"]).agg(n_pior=("pior", "sum"), n_melhor=("melhor", "sum"))
                .reset_index(), on=["symbol", "model", "policy"])
    return t


def latencias(s, alarmes, rng):
    """Horas de cada evento ate o primeiro alarme (C e E), comparado com inicios aleatorios."""
    t0, t1 = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-11-11 23:00")
    h_fim = np.datetime64(t1, "h").astype(np.int64)
    linhas = []
    for (sym, model, pol, seed), a in alarmes[alarmes.policy.isin(["C", "E"])].groupby(
            ["symbol", "model", "policy", "seed"]):
        ts = np.sort(a.timestamp.values.astype("datetime64[h]").astype(np.int64))
        def lat(h0):
            # sem alarme ate o fim: NaN em lat_h (nao detectado) e censura em cens_h para Kaplan-Meier
            j = np.searchsorted(ts, h0, side="left")
            return float(ts[j] - h0) if j < len(ts) else np.nan
        for data, nome in eventos(sym):
            h0 = np.datetime64(pd.Timestamp(data), "h").astype(np.int64)
            linhas.append({"symbol": sym, "model": model, "policy": pol, "seed": seed, "evento": nome,
                           "data": data, "lat_h": lat(h0), "cens_h": float(h_fim - h0), "tipo": "evento"})
        hs = rng.integers(np.datetime64(t0, "h").astype(np.int64), np.datetime64(t1, "h").astype(np.int64), 200)
        for h0 in hs:
            linhas.append({"symbol": sym, "model": model, "policy": pol, "seed": seed, "evento": "acaso",
                           "data": None, "lat_h": lat(int(h0)), "cens_h": float(h_fim - h0), "tipo": "acaso"})
    return pd.DataFrame(linhas)


def blocos_com_evento(blocos):
    b = blocos.copy()
    b["com_evento"] = False
    for sym in ASSETS:
        m = b.symbol == sym
        for data, _ in eventos(sym):
            d = pd.Timestamp(data)
            b.loc[m & (b.start <= d) & (b.end >= d), "com_evento"] = True
    return b


def h2_blocos(b):
    """U_E - U_D por bloco (media das sementes), em blocos com e sem evento."""
    p = b[b.policy.isin(["D", "E"])].groupby(["symbol", "model", "block", "policy", "com_evento"]).theil_u.mean()
    p = p.unstack("policy").reset_index()
    p["dU"] = p["E"] - p["D"]
    return p


def dispersao_z(grid, s):
    """Desvio padrao de z por bloco sob A (global) e D (ancorada), modelo congelado e monitor passivo."""
    linhas = []
    for r in s[s.policy.isin(["A", "D"])].itertuples():
        d = run_dir(grid, r.symbol, r.model, r.policy, r.seed)
        p = pd.read_csv(os.path.join(d, "predictions.csv"), usecols=["z", "block"])
        sd = p.groupby("block").z.std()
        linhas.append({"symbol": r.symbol, "model": r.model, "policy": r.policy, "seed": r.seed,
                       "sd_min": sd.min(), "sd_max": sd.max(), "sd_ratio": sd.max() / sd.min(),
                       "mean_abs_z": p.z.abs().mean()})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------- tabelas
def tab_policies(t, out):
    rows = []
    for sym in ASSETS:
        for i, pol in enumerate(POLICIES):
            cel = []
            for model in MODELS:
                r = t[(t.symbol == sym) & (t.model == model) & (t.policy == pol)].iloc[0]
                nd = 2 if r.U >= 10 else 3
                sinal = "$^{+}$" if r.n_pior == 3 else ("$^{-}$" if r.n_melhor == 3 else "")
                cel += [f"{r.U:.{nd}f} $\\pm$ {r.U_sd:.{nd}f}", f"{r.dm:.1f}{sinal}",
                        f"{r.retr:.0f}" if r.retr else "0", f"{r.acc:.0f}" if r.retr else "--",
                        f"{r.gpu:.1f}"]
            first = f"\\multirow{{{len(POLICIES)}}}{{*}}{{{ASSET[sym]}}}" if i == 0 else ""
            rows.append(f"{first} & {POL[pol]} & " + " & ".join(cel) + " \\\\")
        if sym != ASSETS[-1]:
            rows.append("\\midrule")
    head = ("& & \\multicolumn{5}{c}{LSTM} & \\multicolumn{5}{c}{Transformer} \\\\ \\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\n"
            "Asset & Policy & $U$ & DM & Retr. & Acc. & GPU & $U$ & DM & Retr. & Acc. & GPU")
    tabela(rows, head,
           "Accuracy and cost of each policy over the simulation period (1 January 2023 to 11 November 2024, 16{,}343 hourly "
           "forecasts per run). $U$: Theil's $U$, mean $\\pm$ standard deviation over three seeds. DM: Diebold-Mariano "
           "statistic against persistence, mean over seeds; positive means larger loss than persistence; $^{+}$ ($^{-}$) "
           "marks configurations where all three seeds are significantly worse (better) than persistence at 5\\%. "
           "Retr.\\ and Acc.: fine-tunings attempted and accepted after the rollback check, mean over seeds. "
           "GPU: minutes of fine-tuning, mean over seeds. A to C use global standardization, D, E and the two controls "
           "use persistence-anchored, volatility-scaled normalization.",
           "tab:policies", out, "llrrrrrrrrrr", wide=True, pos="t")


def tab_latency(lat, out):
    rows = []
    for sym in ASSETS:
        for i, pol in enumerate(["C", "E"]):
            cel = []
            for model in MODELS:
                q = lat[(lat.symbol == sym) & (lat.model == model) & (lat.policy == pol)]
                qe, qa = q[q.tipo == "evento"], q[q.tipo == "acaso"]
                ev, ac = qe.lat_h, qa.lat_h
                kme = km_mediana(ev.fillna(qe.cens_h), ev.notna())
                kma = km_mediana(ac.fillna(qa.cens_h), ac.notna())
                cel += [fnum(kme, 0), fnum(kma, 0), f"{100 * (ev <= 72).mean():.0f}",
                        f"{100 * (ac <= 72).mean():.0f}", f"{int(ev.isna().sum())}/{len(ev)}"]
            first = f"\\multirow{{2}}{{*}}{{{ASSET[sym]}}}" if i == 0 else ""
            rows.append(f"{first} & {pol} & " + " & ".join(cel) + " \\\\")
    head = ("& & \\multicolumn{5}{c}{LSTM} & \\multicolumn{5}{c}{Transformer} \\\\ \\cmidrule(lr){3-7}\\cmidrule(lr){8-12}\n"
            "& & \\multicolumn{2}{c}{Median lag (h)} & \\multicolumn{2}{c}{\\% within 72 h} & Miss & "
            "\\multicolumn{2}{c}{Median lag (h)} & \\multicolumn{2}{c}{\\% within 72 h} & Miss \\\\\n"
            "Asset & Policy & Event & Random & Event & Random & & Event & Random & Event & Random &")
    tabela(rows, head,
           "Detection latency of the two triggered policies: hours from each documented market event "
           "(Table~\\ref{tab:events}) to the first alarm, pooled over events and seeds, against the same quantity for "
           "200 onset times drawn uniformly over the simulation period per run. Median lag: Kaplan--Meier median, "
           "with events not followed by any alarm before the end of the simulation treated as censored. Miss: "
           "event--seed pairs with no alarm before the end of the simulation. Alarms of the two backbones coincide "
           "for most events, so the effective number of independent events is the number of rows of "
           "Table~\\ref{tab:events} per asset, not the pooled count. A monitor that reacts to the events "
           "should show a shorter lag and a larger share within 72 hours for the events than for the random onsets.",
           "tab:latency", out, "llrrrrrrrrrr", pos="t")


def tab_events(out):
    rows = [f"{d} & {n} & all \\\\" for d, n in EVENTOS_COMUNS] + [f"{d} & {n} & ETH \\\\" for d, n in EVENTOS_ETH]
    rows.sort()
    tabela(rows, "Date & Event & Assets",
           "Documented market events used as reference for detection latency. The list was fixed from the public "
           "record before any latency was computed and without inspecting the alarm times.",
           "tab:events", out, "lll", pos="t")


def tab_rollback(s, out):
    rows = []
    for pol in ["B", "C", "E", "B_anch", "E_per"]:
        cel = []
        for model in MODELS:
            q = s[(s.policy == pol) & (s.model == model)]
            rej = q.n_rejected.sum() / q.n_retrain.sum()
            r = (q.replay_rmse_rejected / q.replay_rmse_kept).dropna()
            cel += [f"{100 * rej:.0f}", fnum(r.median(), 4), f"{100 * (r > 1).mean():.0f}"]
        rows.append(f"{POL[pol]} & " + " & ".join(cel) + " \\\\")
    head = ("& \\multicolumn{3}{c}{LSTM} & \\multicolumn{3}{c}{Transformer} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
            "Policy & Rejected (\\%) & Ratio & Ratio $>1$ (\\%) & Rejected (\\%) & Ratio & Ratio $>1$ (\\%)")
    tabela(rows, head,
           "Rollback. Rejected: share of fine-tunings rejected by the check on the validation slice, pooled over assets "
           "and seeds. Ratio: RMSE that the rejected models would have had over the following 720 hours divided by the "
           "RMSE of the model that was kept on the same hours, median over runs (runs with at least one rejection); "
           "Ratio $>1$: share of runs where keeping the rejected model would have been worse.",
           "tab:rollback", out, "lrrrrrr", pos="t")


# ---------------------------------------------------------------- figuras
def fig_monthly(b, out):
    fig, axs = plt.subplots(len(MODELS), len(ASSETS), figsize=(7.2, 3.9), sharex=True)
    for i, model in enumerate(MODELS):
        for j, sym in enumerate(ASSETS):
            ax = axs[i, j]
            for data, _ in eventos(sym):
                ax.axvline(pd.Timestamp(data), color="#bbbbbb", lw=0.6, zorder=0)
            for pol in MAIN:
                q = b[(b.symbol == sym) & (b.model == model) & (b.policy == pol)]
                m = q.groupby("start").theil_u.median()
                ax.plot(m.index, m.values, color=PCOL[pol], lw=1.2 if pol in "DE" else 0.9,
                        label=POL_TXT[pol], marker="o", ms=1.8)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.axhline(1, color="#555555", lw=0.6, ls="--")
            if i == 0:
                ax.set_title(ASSET[sym])
            if j == 0:
                ax.set_ylabel(f"{MODEL[model]}\nTheil's $U$")
            ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
            ax.tick_params(axis="x", labelrotation=45, labelsize=6)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_monitor(grid, out, sym=None, model="lstm", seed=1482563973):
    sym = sym or ASSETS[0]
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1.1]})
    for k, (pol, cor, nome) in enumerate([("A", PCOL["A"], "global (A)"), ("D", PCOL["D"], "anchored (D)")]):
        d = run_dir(grid, sym, model, pol, seed)
        p = pd.read_csv(os.path.join(d, "predictions.csv"), parse_dates=["timestamp"])
        cal = json.load(open(os.path.join(d, "metrics.json")))["cusum"]
        if pol == "A":
            axs[0].plot(p.timestamp, p.y, color="#333333", lw=0.6)
            axs[0].set_ylabel("Price (USDT)")
        zc = (p.z - cal["mu"]) / cal["sd"]
        axs[1 + k].plot(p.timestamp, zc, color=cor, lw=0.3)
        axs[1 + k].set_ylabel(f"$z_t$, {nome}")
        axs[1 + k].axhline(0, color="#555555", lw=0.5)
        axs[3].plot(p.timestamp, np.maximum(p.s_plus, p.s_minus) / cal["h"], color=cor, lw=0.5, label=nome,
                    alpha=0.9 if pol == "D" else 0.6, zorder=3 if pol == "D" else 2)
        al = p.timestamp[p.alarm.astype(bool)]
        axs[3].plot(al, np.full(len(al), 1.08 if pol == "A" else 1.18), "|", color=cor, ms=4)
    axs[3].axhline(1, color="#555555", lw=0.6, ls="--")
    axs[3].set_ylim(0, 1.3)
    axs[3].set_ylabel("CUSUM / $h$")
    for ax in axs:
        for data, _ in eventos(sym):
            ax.axvline(pd.Timestamp(data), color="#bbbbbb", lw=0.6, zorder=0)
    axs[3].legend(loc="lower right", ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- manchetes
def manchetes(s, t, lat, h2, dz):
    med = s.groupby(["policy", "model"]).theil_u.median().unstack()
    print("\n== U mediano por politica\n", med.round(4).to_string())
    print("\nmelhor que persistencia (DM p<0.05, stat<0):", int(((s.dm_p < 0.05) & (s.dm_stat < 0)).sum()), "de", len(s))
    print("pior que persistencia (DM p<0.05, stat>0):", int(((s.dm_p < 0.05) & (s.dm_stat > 0)).sum()), "de", len(s))
    for pol in POLICIES:
        q = s[s.policy == pol]
        print(f"  {pol}: pior {int(((q.dm_p < 0.05) & (q.dm_stat > 0)).sum())}/24, melhor "
              f"{int(((q.dm_p < 0.05) & (q.dm_stat < 0)).sum())}/24")
    # H1: D vs B por configuracao
    k = ["symbol", "model", "seed"]
    db = s[s.policy == "D"].set_index(k).theil_u.to_frame("D").join(s[s.policy == "B"].set_index(k).theil_u.rename("B"))
    print("\nH1 D<=B:", int((db.D <= db.B).sum()), "de", len(db))
    de = s[s.policy == "D"].set_index(k).theil_u.to_frame("D").join(s[s.policy == "E"].set_index(k).theil_u.rename("E"))
    print("E<D:", int((de.E < de.D).sum()), "de", len(de), " mediana E/D:", round(float((de.E / de.D).median()), 5))
    for c in ["B_anch", "E_per"]:
        x = s[s.policy == "D"].set_index(k).theil_u.to_frame("D").join(s[s.policy == c].set_index(k).theil_u.rename(c))
        print(f"{c}<D:", int((x[c] < x.D).sum()), "de", len(x), " mediana razao:", round(float((x[c] / x.D).median()), 5))
    print("\nH2 dU=U_E-U_D por bloco (media):\n", h2.groupby(["model", "com_evento"]).dU.agg(["mean", "median", "count"])
          .round(5).to_string())
    print("\nH3 retreinos medios:\n", s.groupby(["policy", "model"]).n_retrain.mean().unstack().round(1).to_string())
    print("alarmes/720h (passivo A, D e ativos C, E):\n",
          (s.groupby(["policy", "model"]).n_alarms.mean() / (s.n_hours.median() / BLOCK_H)).unstack().round(2).to_string())
    print("\nh calibrado:\n", s.groupby(["normalization", "model"]).cusum_h.describe()[["min", "50%", "max"]].round(2)
          .to_string())
    print("ARL0 atingido (global):", s[s.normalization == "global"].cusum_arl0.describe()[["min", "50%", "max"]].round(0)
          .to_dict())
    km = lat.groupby(["policy", "model", "tipo"]).apply(lambda q: km_mediana(q.lat_h.fillna(q.cens_h), q.lat_h.notna()))
    print("\nlatencia (mediana de Kaplan-Meier, h; nao detectados censurados):\n", km.unstack().round(0).to_string())
    print("nao detectados ate o fim:\n", lat.assign(miss=lat.lat_h.isna()).groupby(["policy", "model", "tipo"]).miss
          .mean().unstack().round(3).to_string())
    print("% <=72h:\n", lat.assign(ok=lat.lat_h <= 72).groupby(["policy", "model", "tipo"]).ok.mean().unstack()
          .mul(100).round(0).to_string())
    print("\nsd(z) por bloco, razao max/min (mediana):\n", dz.groupby(["policy", "model"]).sd_ratio.median().unstack()
          .round(2).to_string())
    print("sd(z) faixa:\n", dz.groupby(["policy", "model"]).agg(lo=("sd_min", "median"), hi=("sd_max", "median"))
          .round(3).to_string())
    print("\nGPU total (h):", round(s.gpu_minutes.sum() / 60, 1), " por politica (min, media):\n",
          s.groupby(["policy", "model"]).gpu_minutes.mean().unstack().round(1).to_string())
    g = s.groupby(["policy", "model"])[["n_rejected", "n_retrain"]].sum()
    rej = (g.n_rejected / g.n_retrain.clip(lower=1)).unstack()
    print("\nrejeitados:\n", rej.round(3).to_string())



def tabelas_largas(pasta):
    """O template cas-dc tem duas colunas e as tabelas do artigo 5 sao largas: table -> table*."""
    for f in glob.glob(os.path.join(pasta, "tables", "*.tex")):
        t = open(f).read()
        t2 = t.replace("\\begin{table}[", "\\begin{table*}[").replace("\\end{table}", "\\end{table*}")
        if t2 != t:
            open(f, "w").write(t2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="results/streaming/artigo5_fluxo")
    ap.add_argument("--res", default="results/artigo5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eventos", choices=["publicos", "quebra"], default="publicos",
                    help="publicos: lista EVENTOS_* (ativos reais); quebra: data da quebra das series sinteticas")
    a = ap.parse_args()
    global ASSETS, MODO_EVENTOS
    MODO_EVENTOS = a.eventos
    for d in (a.res, os.path.join(a.out, "tables"), os.path.join(a.out, "figures")):
        os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1482563973)
    s, blocos, alarmes = carregar(a.grid)
    ASSETS = [x for x in ASSET if x in set(s.symbol)]
    t = resumo_politicas(s)
    lat = latencias(s, alarmes, rng)
    b = blocos_com_evento(blocos)
    h2 = h2_blocos(b)
    dz = dispersao_z(a.grid, s)
    for nome, df in [("policies", t), ("latency", lat), ("blocks", b), ("h2_blocks", h2), ("z_dispersion", dz),
                     ("alarms", alarmes)]:
        df.to_csv(os.path.join(a.res, f"{nome}.csv"), index=False)
    tab_policies(t, os.path.join(a.out, "tables", "tab_policies.tex"))
    if MODO_EVENTOS == "publicos":
        tab_events(os.path.join(a.out, "tables", "tab_events.tex"))
    tab_latency(lat, os.path.join(a.out, "tables", "tab_latency.tex"))
    tab_rollback(s, os.path.join(a.out, "tables", "tab_rollback.tex"))
    fig_monthly(b, os.path.join(a.out, "figures", "fig_monthly.pdf"))
    fig_monitor(a.grid, os.path.join(a.out, "figures", "fig_monitor.pdf"))
    tabelas_largas(a.out)
    manchetes(s, t, lat, h2, dz)


if __name__ == "__main__":
    main()
