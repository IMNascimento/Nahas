#!/usr/bin/env python
"""
Artigo 2 — reanalise pedida na revisao (sem treino novo).

1. Distribuicao de referencia do teste de invariancia D:
   - D entre SEMENTES da mesma arquitetura e da mesma normalizacao (5 sementes,
     grades artigo1_principal_H1 + artigo1_sementes_H1 + artigo1_sementes_H1_evomsn,
     H = 1, quatro ativos, LSTM e Transformer). Inclui normalizacoes cujos modelos
     ficam perto da persistencia (ancorada), que sao o caso de falso positivo
     apontado pelo revisor: dois modelos que convergem para a persistencia
     tambem concordam.
   - D entre ARQUITETURAS (LSTM x Transformer) na mesma semente, mesmas grades.
2. IC 95% por bootstrap em blocos moveis (bloco de 168 h, 2000 reamostras) para
   o D LSTM x Transformer de cada configuracao da grade artigo2_degenerescencia.
3. Correcao de Holm nos testes de Diebold-Mariano contra a persistencia
   (72 execucoes por regra).
4. Tabela da razao de aposta (|retorno previsto| / |retorno realizado|) e da
   acuracia direcional por regra e horizonte.

    python analysis/artigo2_revisao.py --res results/artigo2 --out results/artigo2_revisao

Le results/artigo2/resultados.csv (de artigo2_degenerescencia.py) e os CSVs de teste.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

GRADES_REF = ["artigo1_principal_H1", "artigo1_sementes_H1", "artigo1_sementes_H1_evomsn"]
COLS = ["timestamp", "step", "real_value", "predicted_value"]


def rotulo_norm(n: dict) -> str:
    s = n.get("strategy")
    if s == "global":
        return f"global_{n.get('scaler_type')}"
    if s == "local":
        return {"anchored": "anchored", "zscore_target": "window_z", "minmax_target": "window_minmax"}.get(
            n.get("y_mode"), f"local_{n.get('y_mode')}")
    if s == "evomsn":
        return f"evomsn_K{n.get('evomsn_k_scales')}_{n.get('evomsn_predictor')}_{n.get('evomsn_short_horizon_policy')}"
    return str(s)


def csv_teste(d: str) -> str:
    cs = [c for c in glob.glob(os.path.join(d, "csv", "results_*.csv")) if "results_val_" not in c]
    return cs[0] if cs else ""


def carregar_ref(grid_dir: str) -> pd.DataFrame:
    linhas = []
    for g in GRADES_REF:
        for p in sorted(glob.glob(os.path.join(grid_dir, g, "*", "provenance.json"))):
            d = os.path.dirname(p)
            prov = json.load(open(p))
            mt = prov.get("model_type")
            if mt not in ("lstm", "transformer"):
                continue
            keras = ((prov.get("environment") or {}).get("packages") or {}).get("keras")
            if mt == "lstm" and keras == "3.7.0":
                continue          # LSTM com dropout na inferencia (ver artigo); refeitas com 3.9.2
            cfg = prov["config"]
            c = csv_teste(d)
            if not c or int(cfg.get("steps_ahead", 1)) != 1:
                continue
            linhas.append({"grid": g, "run": os.path.basename(d), "symbol": cfg["symbol"], "model": mt,
                           "norm": rotulo_norm(cfg["normalization"]), "seed": int(cfg["seed"]), "csv": c,
                           "keras": keras})
    df = pd.DataFrame(linhas)
    # uma execucao por (symbol, model, norm, seed): fica a mais recente
    return df.sort_values("run").drop_duplicates(["symbol", "model", "norm", "seed"], keep="last")


GRID_DIR = os.path.join(RAIZ, "results", "grid")


def ler(c: str) -> pd.DataFrame:
    if not os.path.exists(c) and "results/grid/" in c:
        # resultados.csv pode ter sido gerado em outra maquina: remapeia para a grade local
        c = os.path.join(GRID_DIR, c.split("results/grid/", 1)[1])
    return pd.read_csv(c, usecols=COLS)


def par(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    m = a.merge(b, on=["timestamp", "step"], suffixes=("_a", "_b"))
    if not np.allclose(m["real_value_a"], m["real_value_b"]):
        raise ValueError("testes diferentes")
    return m


def D_de(m: pd.DataFrame) -> float:
    return float(np.mean(np.abs(m.predicted_value_a - m.predicted_value_b)) / np.mean(np.abs(m.real_value_a)))


def boot_D(m: pd.DataFrame, bloco=168, B=2000, seed=0):
    dif = np.abs(m.predicted_value_a.values - m.predicted_value_b.values)
    ref = np.abs(m.real_value_a.values)
    n = len(dif)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / bloco))
    est = np.empty(B)
    for i in range(B):
        ini = rng.integers(0, n - bloco + 1, nb)
        idx = (ini[:, None] + np.arange(bloco)[None, :]).ravel()[:n]
        est[i] = dif[idx].mean() / ref[idx].mean()
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def sci(x):
    if x == 0 or not np.isfinite(x):
        return "0" if x == 0 else "--"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}{{\\times}}10^{{{e}}}$"


def faixa(v):
    return f"{sci(float(np.min(v)))}--{sci(float(np.max(v)))}"


NORM_TEX = {"global_standard": "Global Z-score", "window_z": "Window Z-score", "window_minmax": "Window min-max",
            "anchored": "Anchored", "evomsn_K3_linear_window_stats": "Multi-scale, \\textsc{window-stats}, $K{=}3$"}


def escrever_tex(out: str, tex: str) -> None:
    os.makedirs(os.path.join(tex, "tables"), exist_ok=True)
    sem = pd.read_csv(os.path.join(out, "D_entre_sementes.csv"))
    arq = pd.read_csv(os.path.join(out, "D_entre_arquiteturas.csv"))
    ics = pd.read_csv(os.path.join(out, "D_ic.csv"))
    dm = pd.read_csv(os.path.join(out, "dm_holm.csv"))
    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize",
         "\\caption{Reference distribution of the invariance statistic $D$ at $H=1$. Upper block: $D$ between two seeds of the same "
         "backbone and between the LSTM and the Transformer at the same seed, for five working normalizations (five seeds, four assets; "
         "ranges over assets and pairs). Lower block: $D$ between the LSTM and the Transformer in the grid of this paper (one seed, "
         "BTC and ETH, $K\\in\\{2,3,4\\}$), with the range of the 95\\% moving-block bootstrap intervals (block of 168 hours).}",
         "\\label{tab:Dref}", "\\begin{tabular}{lccc}", "\\toprule",
         "Normalization & Seeds, LSTM & Seeds, Transformer & LSTM vs Transformer \\\\", "\\midrule"]
    for n in ["global_standard", "window_z", "window_minmax", "evomsn_K3_linear_window_stats", "anchored"]:
        a = sem[(sem.norm == n) & (sem.model == "lstm")].D
        b = sem[(sem.norm == n) & (sem.model == "transformer")].D
        c = arq[arq.norm == n].D
        L.append(f"{NORM_TEX[n]} & {faixa(a)} & {faixa(b)} & {faixa(c)} \\\\")
    L += ["\\midrule", "Grid of this paper & $H$ & $D$ & 95\\% bootstrap bounds \\\\", "\\midrule"]
    for pol, pn in [("legacy", "\\textsc{legacy}"), ("window_stats", "\\textsc{window-stats}")]:
        for H in (1, 6, 24):
            for pr in (["linear", "mlp"] if (pol == "legacy" and H == 1) else [None]):
                g = ics[(ics.policy == pol) & (ics.H == H)]
                if pr:
                    g = g[g.predictor == pr]
                rot = pn + (f", {'linear' if pr == 'linear' else 'MLP'} predictor" if pr else "")
                L.append(f"{rot} & {H} & {faixa(g.D)} & {faixa(np.r_[g.D_lo.min(), g.D_hi.max()])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(tex, "tables", "tab4_reference_D.tex"), "w").write("\n".join(L) + "\n")

    L = ["\\begin{table}[t]", "\\centering", "\\footnotesize",
         "\\caption{Error against persistence and size of the predicted moves, by rule, horizon and auxiliary predictor (both backbones, "
         "both assets, $K\\in\\{2,3,4\\}$; ranges). RMSE ratio: test RMSE over persistence RMSE. DM: Diebold-Mariano statistic "
         "against persistence (positive favours persistence). Rejections: tests with $p<0.05$ after the Holm correction over the 72 "
         "runs of each rule. Bet ratio: mean absolute predicted $H$-step change over mean absolute realized change. DA: directional accuracy.}",
         "\\label{tab:bet}", "\\begin{tabular}{llcccccc}", "\\toprule",
         "Rule & $H$ & Predictor & RMSE ratio & DM & Rejections & Bet ratio & DA \\\\", "\\midrule"]
    for pol, pn in [("legacy", "\\textsc{legacy}"), ("window_stats", "\\textsc{window-stats}")]:
        for H in (1, 6, 24):
            for pr in ("linear", "mlp"):
                g = dm[(dm.policy == pol) & (dm.H == H) & (dm.predictor == pr)]
                L.append(f"{pn} & {H} & {'linear' if pr == 'linear' else 'MLP'} & {g.ratio_persist.min():.2f}--{g.ratio_persist.max():.2f} & "
                         f"{g.dm_stat.min():.1f}--{g.dm_stat.max():.1f} & {int((g.dm_p_holm < 0.05).sum())}/{len(g)} & "
                         f"{g.bet_ratio.min():.2f}--{g.bet_ratio.max():.2f} & {g.dir_acc.min():.3f}--{g.dir_acc.max():.3f} \\\\")
        if pol == "legacy":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(tex, "tables", "tab5_bet.tex"), "w").write("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-dir", default=os.path.join(RAIZ, "results", "grid"))
    ap.add_argument("--res", default=os.path.join(RAIZ, "results", "artigo2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tex", default="", help="pasta do artigo: escreve tables/tab4_reference_D.tex e tab5_bet.tex")
    ap.add_argument("--so-tex", action="store_true", help="so reescreve as tabelas a partir dos CSVs de --out")
    a = ap.parse_args()
    if a.so_tex:
        escrever_tex(a.out, a.tex)
        return 0
    global GRID_DIR
    GRID_DIR = a.grid_dir
    os.makedirs(a.out, exist_ok=True)

    # ---- 1. referencia de D
    ref = carregar_ref(a.grid_dir)
    ref.to_csv(os.path.join(a.out, "ref_runs.csv"), index=False)
    cache = {}

    def get(c):
        if c not in cache:
            cache[c] = ler(c)
        return cache[c]

    sem = []
    for (sym, mod, norm), g in ref.groupby(["symbol", "model", "norm"]):
        for (_, x), (_, y) in itertools.combinations(g.iterrows(), 2):
            sem.append({"symbol": sym, "model": mod, "norm": norm, "seed_a": x.seed, "seed_b": y.seed,
                        "D": D_de(par(get(x.csv), get(y.csv)))})
    sem = pd.DataFrame(sem)
    sem.to_csv(os.path.join(a.out, "D_entre_sementes.csv"), index=False)
    arq = []
    for (sym, norm, seed), g in ref.groupby(["symbol", "norm", "seed"]):
        l, t = g[g.model == "lstm"], g[g.model == "transformer"]
        if len(l) == 1 and len(t) == 1:
            arq.append({"symbol": sym, "norm": norm, "seed": seed,
                        "D": D_de(par(get(l.iloc[0].csv), get(t.iloc[0].csv)))})
    arq = pd.DataFrame(arq)
    arq.to_csv(os.path.join(a.out, "D_entre_arquiteturas.csv"), index=False)

    # ---- 2. IC bootstrap do D da grade do artigo 2
    res = pd.read_csv(os.path.join(a.res, "resultados.csv"))
    ics = []
    for chave, g in res.groupby(["symbol", "H", "K", "predictor", "policy"]):
        l, t = g[g.model == "lstm"], g[g.model == "transformer"]
        if len(l) != 1 or len(t) != 1:
            continue
        m = par(ler(l.iloc[0].test_csv), ler(t.iloc[0].test_csv))
        lo, hi = boot_D(m)
        ics.append({**dict(zip(["symbol", "H", "K", "predictor", "policy"], chave)), "D": D_de(m),
                    "D_lo": lo, "D_hi": hi, "n": len(m)})
    ics = pd.DataFrame(ics)
    ics.to_csv(os.path.join(a.out, "D_ic.csv"), index=False)

    # ---- 3. Holm nos DM
    res["dm_p_holm"] = np.nan
    for pol, g in res.groupby("policy"):
        res.loc[g.index, "dm_p_holm"] = holm(g.dm_p.values)
    res[["symbol", "model", "H", "K", "predictor", "policy", "dm_stat", "dm_p", "dm_p_holm",
         "ratio_persist", "bet_ratio", "dir_acc", "corr_returns"]].to_csv(os.path.join(a.out, "dm_holm.csv"), index=False)

    # ---- resumo impresso (manchetes)
    print(f"referencia: {len(ref)} execucoes, {len(sem)} pares de sementes, {len(arq)} pares de arquiteturas")
    print("\nD entre sementes (min / mediana / max) por normalizacao e modelo:")
    print(sem.groupby(["norm", "model"]).D.agg(["count", "min", "median", "max"]).to_string())
    print("\nD entre arquiteturas na mesma semente:")
    print(arq.groupby("norm").D.agg(["count", "min", "median", "max"]).to_string())
    print("\nD do artigo 2 com IC 95% (bloco 168 h):")
    print(ics.groupby(["policy", "H", "predictor"]).agg(D_min=("D", "min"), D_max=("D", "max"),
                                                         lo_min=("D_lo", "min"), hi_max=("D_hi", "max")).to_string())
    print("\nDM: rejeicoes a 5% sem e com Holm, por regra:")
    for pol, g in res.groupby("policy"):
        print(pol, "n", len(g), "p<0.05", int((g.dm_p < 0.05).sum()), "holm<0.05", int((g.dm_p_holm < 0.05).sum()),
              "dm>0", int((g.dm_stat > 0).sum()), "dm range", round(g.dm_stat.min(), 2), round(g.dm_stat.max(), 2))
        nao = g[g.dm_p_holm >= 0.05]
        if len(nao):
            print("  nao rejeitam apos Holm:", nao[["symbol", "model", "H", "K", "predictor", "dm_stat", "dm_p", "dm_p_holm"]].to_string())
    print("\nrazao de aposta e DA por regra/H/preditor:")
    print(res.groupby(["policy", "H", "predictor"]).agg(bet_min=("bet_ratio", "min"), bet_max=("bet_ratio", "max"),
                                                        da_min=("dir_acc", "min"), da_max=("dir_acc", "max")).to_string())
    if a.tex:
        escrever_tex(a.out, a.tex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
