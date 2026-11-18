#!/usr/bin/env python
"""
Artigo 1 — testes refeitos para a revisao (sem treino; so os CSVs de teste exportados).

O que a versao anterior fazia e por que muda:
  * a Tabela 3 mostrava a MEDIA das estatisticas DM das cinco sementes, o que nao e um teste;
  * para H > 1 o DM do metrics.json usa so o passo 1 (yt[:, 0]), enquanto U usa os H passos;
  * nao havia correcao para comparacoes multiplas.

Saidas em --out (default results/artigo1):
  dm_seeds.csv    H=1, uma linha por execucao (60 configuracoes x 5 sementes): DM contra a
                  persistencia com correcao de Harvey-Leybourne-Newbold (HLN) e lag de Newey-West
                  floor(4 (n/100)^(2/9)), p bicaudal e p ajustado por Holm na familia das 300 execucoes.
  dm_pooled.csv   H=1, uma linha por configuracao: DM sobre a perda media das cinco sementes
                  (d_t = media_s e_{s,t}^2 - e_persist,t^2), p e Holm na familia das 60 configuracoes;
                  mais a contagem de sementes com rejeicao (Holm) em cada direcao.
  dm_horizon.csv  H=6 e H=24 (semente principal): DM por passo h (lag >= h-1) e DM sobre a perda
                  media dos H passos (lag >= H-1), com Holm dentro da familia de cada H.
  mcs.csv         H=1, por ativo: Model Confidence Set (Hansen, Lunde e Nason 2011), estatistica
                  T_max, bootstrap em blocos moveis de 24 h (B=1000), sobre as perdas medias das
                  cinco sementes das 15 configuracoes mais a persistencia; p-valor MCS por modelo.

    CUDA_VISIBLE_DEVICES= ../venv/bin/python analysis/artigo1_testes.py --res results/artigo1
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from artigo1_resultados import alinhar, precos  # noqa: E402

ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def nw_lrv(d: np.ndarray, lag: int) -> float:
    n = len(d)
    dc = d - d.mean()
    v = float(dc @ dc / n)
    for j in range(1, lag + 1):
        v += 2.0 * (1.0 - j / (lag + 1.0)) * float(dc[j:] @ dc[:-j] / n)
    return v


def dm(d: np.ndarray, h: int = 1) -> tuple[float, float]:
    """DM sobre o diferencial de perda d (positivo = modelo pior), HLN, p bicaudal normal."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    lag = max(h - 1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    v = nw_lrv(d, lag)
    if v <= 0:
        return float("nan"), float("nan")
    s = d.mean() / math.sqrt(v / n)
    s *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(math.erfc(abs(s) / math.sqrt(2.0)))


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    m = np.isfinite(p)
    out = np.full_like(p, np.nan)
    idx = np.where(m)[0]
    order = idx[np.argsort(p[idx])]
    k = len(order)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (k - i) * p[j]))
        out[j] = run
    return out


def perdas(r, H: int) -> pd.DataFrame:
    """Erro quadratico do modelo e da persistencia por (origem, passo)."""
    te = alinhar(pd.read_csv(r.test_csv), H, precos(r.symbol))
    te = te[np.isfinite(te["p_t"])]
    y, yh, p = (te[c].to_numpy(float) for c in ("real_value", "predicted_value", "p_t"))
    return pd.DataFrame({"origem": te["origem"].to_numpy(), "step": te["step"].to_numpy(int),
                         "e2": (y - yh) ** 2, "e2p": (y - p) ** 2})


def mcs_tmax(L: np.ndarray, names, B=1000, block=24, alpha=0.10, seed=0):
    """L: n x k perdas. Retorna p-valor MCS por modelo (eliminacao sequencial por T_max)."""
    rng = np.random.default_rng(seed)
    n, k = L.shape
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    vivos = list(range(k))
    pval = {}
    pmax = 0.0
    while len(vivos) > 1:
        Lm = L[:, vivos]
        d = Lm - Lm.mean(axis=1, keepdims=True)          # perda relativa a media do conjunto
        dbar = d.mean(axis=0)
        boot = np.stack([d[i].mean(axis=0) for i in idx])   # B x m
        se = boot.std(axis=0, ddof=1)
        t = dbar / se
        Tb = ((boot - dbar) / se).max(axis=1)
        p = float(np.mean(Tb >= t.max()))
        pmax = max(pmax, p)
        j = vivos[int(np.argmax(t))]
        pval[names[j]] = pmax
        if p >= alpha:
            # conjunto aceito: os restantes recebem o p corrente
            for v in vivos:
                pval.setdefault(names[v], pmax)
            break
        vivos.remove(j)
    if len(vivos) == 1:
        pval[names[vivos[0]]] = 1.0
    return pval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/artigo1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args()
    out = a.out or a.res
    os.makedirs(out, exist_ok=True)
    runs = pd.read_csv(os.path.join(a.res, "runs.csv"))

    # ------------------------------------------------ H=1, por semente e agregado
    h1 = runs[runs.H == 1]
    linhas, pooled, cache = [], [], {}
    for (sym, model, norm), g in h1.groupby(["symbol", "model", "norm"]):
        mats = []
        for _, r in g.iterrows():
            P = perdas(r, 1).set_index("origem")
            cache[(sym, model, norm, int(r.seed))] = P
            s, p = dm(P.e2.to_numpy() - P.e2p.to_numpy())
            linhas.append({"symbol": sym, "model": model, "norm": norm, "seed": int(r.seed), "U": r.U,
                           "dm": s, "p": p, "dm_metrics_json": r.dm_stat})
            mats.append(P.e2)
        M = pd.concat(mats, axis=1).dropna()
        e2p = cache[(sym, model, norm, int(g.seed.iloc[0]))].e2p.reindex(M.index)
        s, p = dm(M.mean(axis=1).to_numpy() - e2p.to_numpy())
        pooled.append({"symbol": sym, "model": model, "norm": norm, "n_seeds": M.shape[1], "n": len(M),
                       "U_pooled": float(np.sqrt(M.mean(axis=1).mean() / e2p.mean())), "dm_pooled": s, "p_pooled": p})
    ds = pd.DataFrame(linhas)
    ds["p_holm"] = holm(ds.p)
    ds["rej_worse"] = (ds.p_holm < 0.05) & (ds.dm > 0)
    ds["rej_better"] = (ds.p_holm < 0.05) & (ds.dm < 0)
    ds.to_csv(os.path.join(out, "dm_seeds.csv"), index=False)
    dp = pd.DataFrame(pooled)
    dp["p_holm"] = holm(dp.p_pooled)
    cnt = ds.groupby(["symbol", "model", "norm"]).agg(n_worse=("rej_worse", "sum"), n_better=("rej_better", "sum"),
                                                     dm_min=("dm", "min"), dm_max=("dm", "max")).reset_index()
    dp = dp.merge(cnt, on=["symbol", "model", "norm"])
    dp.to_csv(os.path.join(out, "dm_pooled.csv"), index=False)

    # ------------------------------------------------ H=6 e H=24, por passo e media dos passos
    hz = []
    for H in (6, 24):
        for _, r in runs[runs.H == H].iterrows():
            P = perdas(r, H)
            for h, g in P.groupby("step"):
                s, p = dm(g.e2.to_numpy() - g.e2p.to_numpy(), h=int(h))
                hz.append({"H": H, "symbol": r.symbol, "model": r.model, "norm": r.norm, "step": int(h), "dm": s, "p": p})
            G = P.groupby("origem")[["e2", "e2p"]].mean()
            s, p = dm(G.e2.to_numpy() - G.e2p.to_numpy(), h=H)
            hz.append({"H": H, "symbol": r.symbol, "model": r.model, "norm": r.norm, "step": 0, "dm": s, "p": p,
                       "U_all": float(np.sqrt(P.e2.mean() / P.e2p.mean()))})
    dh = pd.DataFrame(hz)
    dh["p_holm"] = np.nan
    for H in (6, 24):
        m = dh.H == H
        dh.loc[m, "p_holm"] = holm(dh.loc[m, "p"].to_numpy())
    dh.to_csv(os.path.join(out, "dm_horizon.csv"), index=False)

    # ------------------------------------------------ MCS por ativo (H=1, perda media das sementes)
    mc = []
    for sym in ASSETS:
        cols, names = [], []
        e2p = None
        for (s2, model, norm), g in h1[h1.symbol == sym].groupby(["symbol", "model", "norm"]):
            Ms = pd.concat([cache[(sym, model, norm, int(sd))].e2 for sd in g.seed], axis=1).mean(axis=1)
            cols.append(Ms); names.append(f"{model}|{norm}")
            if e2p is None:
                e2p = cache[(sym, model, norm, int(g.seed.iloc[0]))].e2p
        cols.append(e2p); names.append("persistence|-")
        L = pd.concat(cols, axis=1).dropna().to_numpy()
        pv = mcs_tmax(L / np.mean(L), names, B=a.B)
        for nm in names:
            model, norm = nm.split("|")
            mc.append({"symbol": sym, "model": model, "norm": norm, "mcs_p": pv.get(nm, np.nan), "in_mcs90": pv.get(nm, 0) >= 0.10})
    pd.DataFrame(mc).to_csv(os.path.join(out, "mcs.csv"), index=False)

    # ------------------------------------------------ manchetes
    print("== DM por semente (H=1), Holm em 300 testes")
    print(ds.groupby(["model", "norm"])[["rej_worse", "rej_better"]].sum())
    print("\n== DM sobre perda media (H=1), Holm em 60")
    print(dp[["symbol", "model", "norm", "U_pooled", "dm_pooled", "p_holm", "n_worse", "n_better"]].round(4).to_string())
    print("\n== H>1: DM da media dos passos")
    print(dh[dh.step == 0][["H", "symbol", "model", "norm", "U_all", "dm", "p_holm"]].round(4).to_string())
    print("\n== H>1: por passo, numero de passos com Holm<0.05 (pior / melhor)")
    st = dh[dh.step > 0].assign(w=lambda x: (x.p_holm < .05) & (x.dm > 0), b=lambda x: (x.p_holm < .05) & (x.dm < 0))
    print(st.groupby(["H", "model", "norm"])[["w", "b"]].sum())
    print("\n== MCS 90%")
    print(pd.DataFrame(mc).query("in_mcs90")[["symbol", "model", "norm", "mcs_p"]].to_string())


if __name__ == "__main__":
    main()
