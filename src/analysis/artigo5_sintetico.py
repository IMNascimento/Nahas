"""Artigo 5, revisao: simulacao de fluxo nas series sinteticas com sinal conhecido.

SYNARUSDT  AR(1) no retorno padronizado (phi=0,10), sem quebra: controle de alarmes falsos.
SYNBRKUSDT phi=+0,25 ate 2024-01-01 e -0,25 depois, mesma escala GARCH: deterioracao do modelo com data
           conhecida (o sinal que o modelo aprendeu passa a ter o sinal trocado).

Le results/streaming/<grid>/ (predictions.csv, metrics.json, events.json de cada simulacao) e
results/sinteticos/<SYM>.csv (previsao oraculo E[p_t | F_{t-1}] com a dinamica verdadeira) e grava:
  <res>/u_periodos.csv     U de cada politica e do oraculo no periodo todo, antes e depois da quebra
  <res>/alarmes.csv        alarmes por 720 h e atraso do primeiro alarme apos a quebra (monitor de z)
  <res>/detectores.csv     CUSUM de z e CUSUM do diferencial de perda sobre D congelado (calibrados na
                           validacao para ARL0 = 720 h, como em artigo5_revisao.py --so detect)
  <out>/tables/tab_synthetic.tex

Uso (de src/): python analysis/artigo5_sintetico.py --out <dir_tex>
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from artigo5_revisao import DETECTORES, calibrar, correr, estatisticas  # noqa: E402

SYMS = ["SYNARUSDT", "SYNBRKUSDT"]
MODELS = ["lstm", "transformer"]
POLS = ["A", "B", "C", "D", "E", "B_anch", "E_per"]
SEEDS = [1482563973, 2026382952, 1710911661]
QUEBRA = pd.Timestamp("2024-01-01")
REMOTO = "/mnt/models-ssd/projetos/Nahas/src/"


def local(p):
    return p.replace(REMOTO, "") if p.startswith(REMOTO) else p


def u(y, yh, yl, m=None):
    if m is not None:
        y, yh, yl = y[m], yh[m], yl[m]
    return float(np.sqrt(np.mean((y - yh) ** 2) / np.mean((y - yl) ** 2)))


def oraculo(sym, ts):
    o = pd.read_csv(f"results/sinteticos/{sym}.csv", parse_dates=["timestamp"]).set_index("timestamp")
    return o.oracle_next_close.shift(1).reindex(ts).values


def validacao_local(grid, sym, model, seed):
    info = json.load(open(os.path.join(grid, f"init_{sym}_{model}_anchored_{seed}", "streaming_init.json")))
    v = pd.read_csv(local(info["val_csv"]), parse_dates=["timestamp"]).sort_values("timestamp")
    ok = v.timestamp.diff().dt.total_seconds().eq(3600).values
    y, yh, s = v.real_value.values, v.predicted_value.values, v.scale.values
    yl = np.r_[np.nan, y[:-1]]
    z = (y - yh) / s
    d = z ** 2 - ((y - yl) / s) ** 2
    return z[ok], d[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="results/streaming/revisao_fluxo_sintetico")
    ap.add_argument("--res", default="results/artigo5_sintetico")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261123)
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    rng = np.random.default_rng(a.seed)

    lin_u, lin_al, lin_det = [], [], []
    for sym in SYMS:
        for model in MODELS:
            for seed in SEEDS:
                for pol in POLS:
                    rd = os.path.join(a.grid, f"{sym}_{model}_{pol}_{seed}")
                    p = pd.read_csv(os.path.join(rd, "predictions.csv"), parse_dates=["timestamp"])
                    mt = json.load(open(os.path.join(rd, "metrics.json")))
                    ts = p.timestamp
                    y, yh, yl = p.y.values, p.y_hat.values, p.y_last.values
                    pre, pos = (ts < QUEBRA).values, (ts >= QUEBRA).values
                    tard = (ts >= pd.Timestamp("2024-05-01")).values      # pos-quebra, apos 4 meses de adaptacao
                    lin_u.append({"symbol": sym, "model": model, "seed": seed, "policy": pol,
                                  "U": u(y, yh, yl), "U_pre": u(y, yh, yl, pre), "U_pos": u(y, yh, yl, pos),
                                  "U_pos_tardio": u(y, yh, yl, tard), "n_retrain": mt["n_retrain"],
                                  "n_accepted": mt["n_accepted"]})
                    if pol == "A" and model == "lstm" and seed == SEEDS[0]:
                        orc = oraculo(sym, ts)
                        lin_u.append({"symbol": sym, "model": "oracle", "seed": 0, "policy": "oracle",
                                      "U": u(y, orc, yl), "U_pre": u(y, orc, yl, pre), "U_pos": u(y, orc, yl, pos),
                                      "U_pos_tardio": u(y, orc, yl, tard), "n_retrain": 0, "n_accepted": 0})
                    al = p.alarm.values.astype(bool)
                    tal = ts[al]
                    pos_al = tal[tal >= QUEBRA]
                    lin_al.append({"symbol": sym, "model": model, "seed": seed, "policy": pol,
                                   "alarms_720h": al.sum() / (len(p) / 720),
                                   "alarms_720h_pre": al[pre].sum() / (pre.sum() / 720),
                                   "alarms_720h_pos": al[pos].sum() / (pos.sum() / 720),
                                   "atraso_h": (pos_al.iloc[0] - QUEBRA).total_seconds() / 3600 if len(pos_al) else np.nan})
                # detectores sobre D congelado, calibrados na validacao (mesmo protocolo da injecao)
                zr, dr = validacao_local(a.grid, sym, model, seed)
                refs = estatisticas(zr, dr, zr, dr)
                p = pd.read_csv(os.path.join(a.grid, f"{sym}_{model}_D_{seed}", "predictions.csv"),
                                parse_dates=["timestamp"])
                y, yh, yl, s = p.y.values, p.y_hat.values, p.y_last.values, p.scale.values
                z = (y - yh) / s
                st = estatisticas(z, z ** 2 - ((y - yl) / s) ** 2, zr, dr)
                ts = p.timestamp
                pre = (ts < QUEBRA).values
                for nome in ["CUSUM $z$", "CUSUM $z^2$", "CUSUM loss diff."]:
                    cls, chave, _ = DETECTORES[nome]
                    thr, arl0, ok = calibrar(nome, refs[chave], rng)
                    al = np.array(correr(cls(thr), st[chave]), dtype=int)
                    tal = ts.values[al] if len(al) else np.array([], dtype="datetime64[ns]")
                    pos_al = tal[tal >= np.datetime64(QUEBRA)]
                    lin_det.append({"symbol": sym, "model": model, "seed": seed, "detector": nome, "thr": thr,
                                    "arl0": arl0, "ok": ok,
                                    "alarms_720h_pre": (al < pre.sum()).sum() / (pre.sum() / 720),
                                    "alarms_720h_pos": (al >= pre.sum()).sum() / ((~pre).sum() / 720),
                                    "atraso_h": (pos_al[0] - np.datetime64(QUEBRA)) / np.timedelta64(1, "h")
                                    if len(pos_al) else np.nan})
                print("ok", sym, model, seed, flush=True)

    U, AL, DET = pd.DataFrame(lin_u), pd.DataFrame(lin_al), pd.DataFrame(lin_det)
    U.to_csv(os.path.join(a.res, "u_periodos.csv"), index=False)
    AL.to_csv(os.path.join(a.res, "alarmes.csv"), index=False)
    DET.to_csv(os.path.join(a.res, "detectores.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n== U mediano (3 sementes)")
    print(U.groupby(["symbol", "model", "policy"])[["U", "U_pre", "U_pos", "U_pos_tardio", "n_retrain",
                                                     "n_accepted"]].median().round(4).to_string())
    print("\n== alarmes (monitor de z da politica), mediana")
    print(AL.groupby(["symbol", "model", "policy"])[["alarms_720h", "alarms_720h_pre", "alarms_720h_pos",
                                                      "atraso_h"]].median().round(2).to_string())
    print("\n== atraso por semente (SYNBRK)")
    print(AL[AL.symbol == "SYNBRKUSDT"].pivot_table(index=["model", "policy"], columns="seed",
                                                     values="atraso_h").to_string())
    print("\n== detectores sobre D congelado")
    print(DET.groupby(["symbol", "model", "detector"])[["arl0", "alarms_720h_pre", "alarms_720h_pos",
                                                         "atraso_h"]].median().round(2).to_string())
    print(DET.pivot_table(index=["symbol", "model", "detector"], columns="seed", values="atraso_h").to_string())
    print("calibracoes ok:", DET.ok.mean())
    print(tab_sintetico(U, DET, a.out))


def tab_sintetico(U, DET, out):
    nome_s = {"SYNARUSDT": "SYN-AR", "SYNBRKUSDT": "SYN-BRK"}
    nome_p = {"oracle": "Oracle", "D": "D (frozen)", "E": "E (CUSUM fine-tuning)", "B_anch": "B$_\\mathrm{anch}$ (periodic)"}
    g = U.groupby(["symbol", "model", "policy"])[["U_pre", "U_pos", "U_pos_tardio", "n_retrain"]].median()
    dl = DET[DET.symbol == "SYNBRKUSDT"].groupby(["model", "detector"]).atraso_h.median()
    L = []
    for sym in SYMS:
        L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{nome_s[sym]}}}}} \\\\")
        o = g.loc[(sym, "oracle", "oracle")]
        L.append(f"& Oracle & {o.U_pre:.3f} & {o.U_pos:.3f} & {o.U_pos_tardio:.3f} & -- & & -- \\\\")
        for pol in ["D", "E", "B_anch"]:
            c = []
            for m in MODELS:
                r = g.loc[(sym, m, pol)]
                c.append(r)
            ln, tr = c
            L.append(f"& {nome_p[pol]} & {ln.U_pre:.3f} / {tr.U_pre:.3f} & {ln.U_pos:.3f} / {tr.U_pos:.3f} & "
                     f"{ln.U_pos_tardio:.3f} / {tr.U_pos_tardio:.3f} & {ln.n_retrain:.0f} / {tr.n_retrain:.0f} \\\\")
    corpo = "\n".join(L).replace("& -- & & --", "& --")
    txt = r"""\begin{table*}[t]
\centering
\footnotesize
\caption{Streaming simulation on two synthetic series with known signal (same calendar, GARCH(1,1) volatility with $t_4$ shocks and protocol as the real series; LSTM / Transformer, median over three seeds). SYN-AR: AR(1) in the standardized return with $\phi=0.10$ throughout. SYN-BRK: $\phi=+0.25$ until 1 January 2024 and $-0.25$ afterwards. Theil's $U$ against persistence in 2023 (before the break), in 2024 (after it) and from May 2024 (after four months of adaptation); Oracle: forecast with the true conditional mean. Retrain: fine-tuning attempts per run over the whole simulation. The global-standardization policies (A--C) have $U$ between 5 and 127 on both series and are omitted.}
\label{tab:synthetic}
\begin{tabular}{llrrrr}
\toprule
& Policy & $U$ 2023 & $U$ 2024 & $U$ May--Nov 2024 & Retrain \\
\midrule
""" + corpo + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    open(os.path.join(out, "tables", "tab_synthetic.tex"), "w").write(txt)
    return dl


if __name__ == "__main__":
    main()
