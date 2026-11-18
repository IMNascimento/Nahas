#!/usr/bin/env python
"""
Artigo 4 — analises pedidas na revisao (18/11/2026), so CPU, sobre as celulas ja treinadas.

Le results/artigo4/{cells.csv, ablations.csv, ablation_cells.csv} (gerados por artigo4_anova.py),
os metrics.json de cada celula e, com --ols, o banco de precos. Escreve em --out:

  anova_fl.csv        ANOVA tipo II do modelo do artigo com p de permutacao Freedman-Lane
                      (residuos do modelo reduzido permutados; --perms permutacoes) e omega2
                      generalizado (Olejnik & Algina 2003; ativo e semente como fatores medidos)
  anova_random_asset.csv  ativo como fator aleatorio: cada termo fixo sem ativo testado contra a
                      sua interacao com o ativo, num modelo fatorial completo norm x arch x L x
                      ativo (+ semente); o residuo e a variacao entre sementes
  mixedlm_asset.csv   modelo misto com intercepto aleatorio por ativo e por ativo:norm (log U)
  pareados.csv        comparacoes pareadas entre normalizacoes dentro de cada arquitetura sobre
                      log U: Wilcoxon pareado por (semente, L, ativo), Holm nas 10 por arquitetura
  ablacoes_holm.csv   as 6 comparacoes das ablacoes com correcao de Holm
  decomp_subsets.csv  parcela da SS de log U por termo, com todas as normalizacoes, sem a Z global
                      e sem a Z global nem a ancorada
  dm_da.csv           por normalizacao x arquitetura: celulas com U<1, DM significativamente melhor/
                      pior que a persistencia (p<0,05; e com Holm sobre as 1200), DA mediana
  ols_linear.csv      (--ols) backbone linear resolvido por minimos quadrados fechados sobre as
                      mesmas janelas, mesmo split 70/15/15 com embargo: o otimo afim que a escala
                      global nao altera (OLS e invariante a reescala afim de entradas e alvo).
                      Na revisao de 18/11/2026 rodou com --prices-dir (CSVs extraidos de
                      dumps/nocapital_20261026.sql.gz); o RMSE da persistencia bateu com a grade
                      nas 16 combinacoes (diferenca maxima 6e-14).

    CUDA_VISIBLE_DEVICES= PYTHONPATH=../.libs_analise ../venv/bin/python analysis/artigo4_revisao.py \
        --res results/artigo4 --out results/artigo4_revisao --perms 4999 [--ols]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FACT = ["norm", "arch", "L", "asset"]
TERMS_PAPER = [("norm",), ("arch",), ("L",), ("asset",), ("norm", "arch"), ("norm", "L"), ("norm", "asset"),
               ("arch", "L"), ("arch", "asset"), ("L", "asset"), ("seed",)]
MEASURED = {"asset", "seed"}


# ------------------------------------------------------------------ algebra
def _dummies(df, term):
    """colunas de contraste (tratamento) do termo: produto das dummies sem a referencia."""
    mats = []
    for f in term:
        lv = sorted(df[f].unique())
        mats.append(np.stack([(df[f] == v).to_numpy(float) for v in lv[1:]], axis=1))
    out = mats[0]
    for m in mats[1:]:
        out = np.einsum("ni,nj->nij", out, m).reshape(len(df), -1)
    return out


def _proj(df, terms):
    X = np.column_stack([np.ones(len(df))] + [_dummies(df, t) for t in terms])
    Q, R = np.linalg.qr(X)
    keep = np.abs(np.diag(R)) > 1e-9 * np.abs(R).max()
    return Q[:, keep]


def _rss(Q, Y):
    """RSS de cada coluna de Y apos projetar em span(Q)."""
    return (Y ** 2).sum(0) - ((Q.T @ Y) ** 2).sum(0)


def anova_fl(df, y, terms, perms, rng):
    """Tipo II com p de Freedman-Lane. Para o termo T: M0 = termos que nao contem T (exceto T),
    M1 = M0 + T; F = [(RSS0-RSS1)/df_T] / [RSS_full/df_res]. Permutacao: y* = P0 y + perm(e0)."""
    Y = df[y].to_numpy(float)
    Qf = _proj(df, terms)
    n = len(df)
    df_res = n - Qf.shape[1]
    rss_full = _rss(Qf, Y[:, None])[0]
    ss_tot = ((Y - Y.mean()) ** 2).sum()
    rows = []
    for T in terms:
        m0 = [t for t in terms if not set(T) <= set(t)]
        Q0, Q1 = _proj(df, m0), _proj(df, m0 + [T])
        dft = Q1.shape[1] - Q0.shape[1]
        r0, r1 = _rss(Q0, Y[:, None])[0], _rss(Q1, Y[:, None])[0]
        F = ((r0 - r1) / dft) / (rss_full / df_res)
        p_fl = np.nan
        if perms:
            fit0 = Y - (Y - Q0 @ (Q0.T @ Y))
            e0 = Y - fit0
            cnt, done = 0, 0
            while done < perms:
                b = min(500, perms - done)
                idx = np.stack([rng.permutation(n) for _ in range(b)], axis=1)
                Ys = fit0[:, None] + e0[idx]
                Fs = ((_rss(Q0, Ys) - _rss(Q1, Ys)) / dft) / (_rss(Qf, Ys) / df_res)
                cnt += int((Fs >= F - 1e-12).sum())
                done += b
            p_fl = (cnt + 1) / (perms + 1)
        from scipy import stats
        rows.append({"term": ":".join(T), "df": dft, "ss": r0 - r1, "F": F, "p": stats.f.sf(F, dft, df_res), "p_fl": p_fl})
    res = pd.DataFrame(rows)
    ms_res = rss_full / df_res
    res["omega2"] = (res.ss - res.df * ms_res) / (ss_tot + ms_res)
    # omega2 generalizado (Olejnik & Algina 2003): fatores medidos (ativo, semente) e suas interacoes
    # ficam sempre no denominador; o efeito so entra no proprio denominador se for manipulado.
    meas = res[res.term.apply(lambda t: bool(set(t.split(":")) & MEASURED))]
    meas_part = (meas.ss - meas.df * ms_res).clip(lower=0).sum()
    def og(r):
        num = r.ss - r.df * ms_res
        manip = not (set(r.term.split(":")) & MEASURED)
        return num / ((num if manip else 0.0) + meas_part + n * ms_res)
    res["omega2_G"] = res.apply(og, axis=1)
    res["residual_ss"], res["residual_df"] = rss_full, df_res
    return res.sort_values("omega2", ascending=False).reset_index(drop=True)


def random_asset(df, y):
    """Modelo fatorial completo norm x arch x L x ativo + semente (balanceado; tipo I = tipo II).
    Ativo aleatorio: termo fixo T testado contra T:ativo (expected mean squares de um desenho misto
    com ativo aleatorio e os demais fixos, desprezando interacoes de ordem superior com L)."""
    from scipy import stats
    allterms = []
    for k in range(1, 5):
        allterms += list(itertools.combinations(FACT, k))
    terms = allterms + [("seed",)]
    Y = df[y].to_numpy(float)[:, None]
    ss, dfs = {}, {}
    Qprev = _proj(df, [])
    acc = []
    for t in terms:  # sequencial; balanceado => igual ao tipo II
        acc.append(t)
        Qn = _proj(df, acc)
        ss[t] = _rss(Qprev, Y)[0] - _rss(Qn, Y)[0]
        dfs[t] = Qn.shape[1] - Qprev.shape[1]
        Qprev = Qn
    rss = _rss(Qprev, Y)[0]
    dres = len(df) - Qprev.shape[1]
    rows = []
    for t in terms:
        if "asset" in t or t == ("seed",):
            continue
        den = tuple(sorted(set(t) | {"asset"}, key=FACT.index))
        F = (ss[t] / dfs[t]) / (ss[den] / dfs[den])
        rows.append({"term": ":".join(t), "df": dfs[t], "df_den": dfs[den], "den": ":".join(den), "F": F,
                     "p": stats.f.sf(F, dfs[t], dfs[den]),
                     "F_vs_residual": (ss[t] / dfs[t]) / (rss / dres), "df_res": dres})
    return pd.DataFrame(rows)


def mixed_asset(df):
    import statsmodels.formula.api as smf
    out = []
    d = df.copy()
    d["asset_norm"] = d.asset + "_" + d.norm
    md = smf.mixedlm("log_U ~ C(norm)*C(arch) + C(L)", data=d, groups=d["asset"],
                     vc_formula={"asset_norm": "0 + C(asset_norm)"}, re_formula="1").fit(reml=True)
    for name, v in md.params.items():
        out.append({"param": name, "coef": v, "se": md.bse.get(name, np.nan), "p": md.pvalues.get(name, np.nan)})
    out.append({"param": "var_asset", "coef": float(md.cov_re.iloc[0, 0])})
    for k, v in zip(md.model.exog_vc.names, md.vcomp):
        out.append({"param": f"var_{k}", "coef": float(v)})
    out.append({"param": "var_residual", "coef": float(md.scale)})
    # teste de Wald conjunto dos efeitos de norm e norm:arch
    names = list(md.params.index)
    for lab, pref in [("wald_norm", "C(norm)[T."), ("wald_norm_arch", "C(norm)[T.")]:
        idx = [i for i, n in enumerate(names) if n.startswith(pref) and ((":" in n) == (lab == "wald_norm_arch"))]
        if idx:
            R = np.zeros((len(idx), len(names)))
            for r, i in enumerate(idx):
                R[r, i] = 1
            w = md.wald_test(R, scalar=True)
            out.append({"param": lab, "coef": float(w.statistic), "p": float(w.pvalue), "se": len(idx)})
    return pd.DataFrame(out)


def pareados(df):
    from scipy import stats
    from statsmodels.stats.multitest import multipletests
    rows = []
    for arch, g in df.groupby("arch"):
        pv = g.pivot_table(index=["seed", "L", "asset"], columns="norm", values="log_U")
        sub = []
        for a, b in itertools.combinations(sorted(pv.columns), 2):
            d = (pv[a] - pv[b]).dropna()
            w = stats.wilcoxon(d)
            sub.append({"arch": arch, "a": a, "b": b, "n": len(d), "median_diff": float(d.median()),
                        "mean_diff": float(d.mean()), "n_a_better": int((d < 0).sum()), "W": float(w.statistic), "p": float(w.pvalue)})
        s = pd.DataFrame(sub)
        s["p_holm"] = multipletests(s.p, method="holm")[1]
        rows.append(s)
    return pd.concat(rows, ignore_index=True)


def ablacoes_holm(ab):
    from statsmodels.stats.multitest import multipletests
    ab = ab.copy()
    ab["p_holm"] = multipletests(ab.p, method="holm")[1]
    return ab


def decomp_subsets(df):
    out = []
    subsets = {"all": df.norm.unique(), "no_global": [n for n in df.norm.unique() if n != "global"],
               "no_global_no_anchored": [n for n in df.norm.unique() if n not in ("global", "anchored")]}
    for lab, keep in subsets.items():
        d = df[df.norm.isin(keep)].reset_index(drop=True)
        an = anova_fl(d, "log_U", TERMS_PAPER, 0, None)
        tot = an.ss.sum() + an.residual_ss.iloc[0]
        for r in an.itertuples():
            out.append({"subset": lab, "term": r.term, "share": r.ss / tot, "F": r.F, "p": r.p, "omega2": r.omega2})
        out.append({"subset": lab, "term": "Residual", "share": an.residual_ss.iloc[0] / tot})
    return pd.DataFrame(out)


def dm_da(df):
    from statsmodels.stats.multitest import multipletests
    rows = []
    for r in df.itertuples():
        m = json.load(open(os.path.join(r.run_dir, "metrics.json")))["baselines"]
        dm = m["dm_model_vs_persistence"]
        rows.append({"norm": r.norm, "arch": r.arch, "U": r.U, "dm": dm["dm_stat"], "p": dm["p_value"],
                     "da": m["mimicry"]["directional_accuracy"]})
    c = pd.DataFrame(rows)
    c["p_holm"] = multipletests(c.p, method="holm")[1]
    g = c.groupby(["norm", "arch"])
    s = pd.DataFrame({"n": g.size(), "n_U_lt_1": g.apply(lambda x: int((x.U < 1).sum())),
                      "n_better_p05": g.apply(lambda x: int(((x.dm < 0) & (x.p < 0.05)).sum())),
                      "n_worse_p05": g.apply(lambda x: int(((x.dm > 0) & (x.p < 0.05)).sum())),
                      "n_better_holm": g.apply(lambda x: int(((x.dm < 0) & (x.p_holm < 0.05)).sum())),
                      "n_worse_holm": g.apply(lambda x: int(((x.dm > 0) & (x.p_holm < 0.05)).sum())),
                      "da_median": g.da.median(), "da_min": g.da.min(), "da_max": g.da.max()}).reset_index()
    return s, c


# ------------------------------------------------------------------ OLS
def _janelas_alvo(t, L, h):
    """igual a ModelService._build_target_windows (sem importar o servico)."""
    n = len(t) - L - h + 1
    return np.stack([t[i:i + L] for i in range(n)])[:, :, None]


def _precos(asset, prices_dir):
    if prices_dir:  # CSV por ativo exportado de price_history (timestamp,open,high,low,close,volume,...,currency)
        df = pd.read_csv(os.path.join(prices_dir, f"{asset}.csv"), parse_dates=["timestamp"]).sort_values("timestamp")
        df = df[(df.timestamp >= "2017-08-18 00:00:00") & (df.timestamp <= "2024-11-11 23:59:59")]
    else:
        from database.model_nocapital import PriceHistory
        df = PriceHistory.get_between_dates(start_date="2017-08-18 00:00:00", end_date="2024-11-11 23:59:59",
                                            symbol=asset, interval="1h", with_meta=True)
    return df[df["currency"] == "USDT"] if "currency" in df.columns else df


def ols_linear(cells, prices_dir=None):
    """Backbone linear por minimos quadrados fechados, mesmas janelas e split do Nahas.
    Validacao: o RMSE da persistencia nas janelas reconstruidas tem de bater com o da grade."""
    from data.data_processing import DataProcessor
    rows = []
    cols = ["close", "open", "high", "low", "volume"]
    ref = cells[(cells.arch == "linear") & (cells.norm == "global")]
    for asset in sorted(cells.asset.unique()):
        df = _precos(asset, prices_dir)
        data_df = df[cols + ["timestamp"]].dropna().reset_index(drop=True)
        for L in sorted(cells.L.unique()):
            proc = DataProcessor(window_size=int(L), scaler_type="standard")
            X, y, ts = proc.create_windows_and_timestamps(data_df, coluna_alvo="close", steps_ahead=1,
                                                          timestamp_col="timestamp", ts_mode="horizon")
            tw = _janelas_alvo(data_df["close"].values.astype(float), int(L), 1)
            X = np.concatenate([X, tw], axis=2)
            sl = proc.split_indices(len(X), train_size=0.7, validation_size=0.15, embargo=int(L))
            y = np.asarray(y).reshape(len(X), -1)[:, 0]
            Xf = X.reshape(len(X), -1)
            Xtr, ytr, Xte, yte = Xf[sl["train"]], y[sl["train"]], Xf[sl["test"]], y[sl["test"]]
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd[sd == 0] = 1
            A = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
            coef, *_ = np.linalg.lstsq(A, ytr, rcond=1e-10)
            pred = np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd]) @ coef
            pers = tw[sl["test"], -1, 0]
            rmse, rmse_p = float(np.sqrt(np.mean((pred - yte) ** 2))), float(np.sqrt(np.mean((pers - yte) ** 2)))
            # mesmo OLS com o alvo e as entradas em retorno relativo ao ultimo preco (sem nivel)
            r = ref[(ref.asset == asset) & (ref.L == L)]
            rows.append({"asset": asset, "L": int(L), "n_train": len(ytr), "n_test": len(yte),
                         "rmse_ols": rmse, "rmse_persist": rmse_p, "U_ols": rmse / rmse_p,
                         "test_start": str(np.asarray(ts)[sl["test"]][0]),
                         "rmse_persist_grid": float(r.rmse_persist.iloc[0]) if len(r) else np.nan,
                         "U_sgd_median": float(r.U.median()) if len(r) else np.nan,
                         "U_sgd_min": float(r.U.min()) if len(r) else np.nan, "U_sgd_max": float(r.U.max()) if len(r) else np.nan,
                         "train_max_close": float(tw[sl["train"], -1, 0].max()), "test_max_close": float(yte.max())})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/artigo4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--perms", type=int, default=4999)
    ap.add_argument("--ols", action="store_true")
    ap.add_argument("--only-ols", action="store_true")
    ap.add_argument("--prices-dir", default=None, help="CSVs por ativo em vez do banco (ex.: extraidos do dump nocapital_*.sql.gz)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cells = pd.read_csv(os.path.join(a.res, "cells.csv"))
    w = lambda d, n: d.to_csv(os.path.join(a.out, n), index=False)  # noqa: E731
    if not a.only_ols:
        rng = np.random.default_rng(1482563973)
        an = anova_fl(cells, "log_rmse", TERMS_PAPER, a.perms, rng)
        w(an, "anova_fl.csv"); print(an.round(4).to_string(), flush=True)
        ra = random_asset(cells, "log_rmse")
        w(ra, "anova_random_asset.csv"); print(ra.round(4).to_string(), flush=True)
        try:
            mx = mixed_asset(cells)
            w(mx, "mixedlm_asset.csv"); print(mx.round(4).to_string(), flush=True)
        except Exception as e:  # noqa: BLE001
            print("mixedlm falhou:", e)
        pr = pareados(cells)
        w(pr, "pareados.csv"); print(pr.round(4).to_string(), flush=True)
        ab = ablacoes_holm(pd.read_csv(os.path.join(a.res, "ablations.csv")))
        w(ab, "ablacoes_holm.csv"); print(ab[["ablation", "asset", "t", "p", "p_holm"]].round(4).to_string())
        ds = decomp_subsets(cells)
        w(ds, "decomp_subsets.csv"); print(ds.pivot(index="term", columns="subset", values="share").round(3).to_string())
        s, c = dm_da(cells)
        w(s, "dm_da.csv"); w(c, "dm_da_cells.csv"); print(s.round(3).to_string())
        abc = pd.read_csv(os.path.join(a.res, "ablation_cells.csv"))
        print("GPU-h ablacoes (soma duration_s):", round(abc.duration_s.sum() / 3600, 1), "n=", len(abc),
              "| media h por arch:", (abc.groupby("arch").duration_s.mean() / 3600).round(2).to_dict())
        print("GPU-h desenho principal:", round(cells.duration_s.sum() / 3600, 1))
    if a.ols or a.only_ols:
        ol = ols_linear(cells, a.prices_dir)
        w(ol, "ols_linear.csv"); print(ol.round(4).to_string())


if __name__ == "__main__":
    main()
