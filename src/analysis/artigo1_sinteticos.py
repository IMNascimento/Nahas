"""Artigo 1, revisao: series sinteticas, Transformer com codificacao posicional e ablacao da escala.

Le as grades (so as execucoes listadas no grid_summary.json de cada uma) e grava em --out/tables:
  tab_synthetic.tex       U mediano [min, max] por serie x operador x backbone (3 sementes), U do oraculo
                          no teste, fracao do ganho do oraculo recuperada e contagem de DM contra a
                          persistencia (HLN, Holm sobre todas as execucoes da tabela); painel B com o
                          ajuste do Transformer ancorado (lr x dropout) nas series com sinal.
  tab_pe.tex              Transformer sem e com codificacao posicional senoidal (mesmas 3 sementes).
  tab_scale_ablation.tex  ancora no ultimo preco com escala |p| (relative_last) contra a escala
                          |p| sigma_W sqrt(h) (anchored), mesmas 3 sementes.
e --out/sinteticos_runs.csv com uma linha por execucao.

Uso (de src/):
  python analysis/artigo1_sinteticos.py --grid ../../Nahas/src/results/grid \
      --sint ../../Nahas/src/results/sinteticos --out /tmp/a1rev
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from artigo1_testes import dm, holm  # noqa: E402

SEEDS3 = [1482563973, 2026382952, 1710911661]
SERIES = [("SYNRWUSDT", "SYN-RW"), ("SYNARUSDT", "SYN-AR"), ("SYNTARUSDT", "SYN-TAR")]
BACKS = [("lstm", "LSTM"), ("transformer", "Transformer"), ("linear", "Linear")]
OPS = [("global", "Global Z"), ("window", "Window Z"), ("anchored", "Anchored")]
ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def operador(norm: dict) -> str:
    if norm.get("strategy") == "global":
        return "global"
    y = norm.get("y_mode")
    return {"anchored": "anchored", "zscore_target": "window", "relative_last": "relative_last",
            "minmax_target": "window_minmax"}.get(y, str(y))


def carregar(grid_dir: str) -> pd.DataFrame:
    s = json.load(open(os.path.join(grid_dir, "grid_summary.json")))
    ids = [r["run_id"] for r in s["summary"] if r.get("run_id")]
    linhas = []
    for rid in ids:
        d = os.path.join(grid_dir, rid)
        hp = json.load(open(glob.glob(os.path.join(d, "hiperparams", "*.json"))[0]))
        m = json.load(open(os.path.join(d, "metrics.json")))
        b = m["baselines"]
        csv = [f for f in glob.glob(os.path.join(d, "csv", "results_*.csv")) if "results_val_" not in f][0]
        linhas.append(dict(run_id=rid, symbol=hp["symbol"], model=hp["model_type"], seed=hp["seed"],
                           op=operador(hp["normalization"]), lr=hp["learning_rate"], dropout=hp["dropout"],
                           pe=hp.get("positional_encoding", "none"),
                           U=b["model"]["rmse"] / b["persistence"]["rmse"], test_csv=csv))
    return pd.DataFrame(linhas)


def perdas_sint(test_csv: str, serie: pd.DataFrame):
    """Perdas do modelo, da persistencia e do oraculo no teste (H=1). O banco guarda o preco arredondado,
    entao alvo e persistencia vem do proprio CSV (real_value de t e de t-1); o oraculo vem do DGP."""
    te = pd.read_csv(test_csv, parse_dates=["timestamp"])
    te = te[te["step"] == 1].sort_values("timestamp").reset_index(drop=True)
    consec = te["timestamp"].diff() == pd.Timedelta(hours=1)
    y = te["real_value"].to_numpy(float)
    p = np.r_[np.nan, y[:-1]]
    orc = serie.set_index("timestamp")["oracle_next_close"].shift(1).reindex(te["timestamp"]).to_numpy(float)
    real = serie.set_index("timestamp")["close"].reindex(te["timestamp"]).to_numpy(float)
    assert np.allclose(real, y, rtol=1e-4), test_csv
    ok = consec.to_numpy() & np.isfinite(orc)
    y, yh, p, o = y[ok], te["predicted_value"].to_numpy(float)[ok], p[ok], orc[ok]
    return (y - yh) ** 2, (y - p) ** 2, (y - o) ** 2


def fmt_u(v):
    return f"{np.median(v):.3f}" if np.median(v) >= 10 else f"{np.median(v):.4f}"


def faixa(v):
    lo, hi = min(v), max(v)
    d = 1 if hi >= 10 else 4
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    ap.add_argument("--sint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)

    # ---------------- sinteticos
    syn = carregar(os.path.join(a.grid, "revisao_sintetico_H1"))
    syn["painel"] = "A"
    aj = carregar(os.path.join(a.grid, "revisao_transformer_sintetico_ajuste"))
    aj["painel"] = "B"
    runs = pd.concat([syn, aj], ignore_index=True)
    series = {s: pd.read_csv(os.path.join(a.sint, f"{s}.csv"), parse_dates=["timestamp"]) for s, _ in SERIES}
    oraculo = {}
    for i, r in runs.iterrows():
        e2, e2p, e2o = perdas_sint(r.test_csv, series[r.symbol])
        runs.loc[i, "U_csv"] = np.sqrt(e2.mean() / e2p.mean())
        s, p = dm(e2 - e2p, 1)
        runs.loc[i, "dm"], runs.loc[i, "p"] = s, p
        runs.loc[i, "gain"] = (e2p.mean() - e2.mean()) / (e2p.mean() - e2o.mean())
        if r.symbol not in oraculo:
            so, po = dm(e2o - e2p, 1)
            oraculo[r.symbol] = dict(U=np.sqrt(e2o.mean() / e2p.mean()), dm=so, p=po, n=len(e2))
    runs["p_holm"] = holm(runs["p"].to_numpy())
    runs["melhor"] = (runs.p_holm < 0.05) & (runs.dm < 0)
    runs["pior"] = (runs.p_holm < 0.05) & (runs.dm > 0)
    assert (abs(runs.U / runs.U_csv - 1) < 2e-4).all(), runs.loc[abs(runs.U / runs.U_csv - 1) >= 2e-4, ["run_id", "U", "U_csv"]]
    runs.drop(columns="test_csv").to_csv(os.path.join(a.out, "sinteticos_runs.csv"), index=False)
    print("oraculo:", json.dumps(oraculo, indent=1))

    L = [r"\begin{table*}[t]", r"\centering", r"\footnotesize",
         r"\caption{Synthetic hourly series with a known predictable component (Section~\ref{sec:res-synth}). "
         r"All three share the calendar, the 70/15/15 partition, the GARCH(1,1) volatility with Student-$t$(4) "
         r"innovations and the shocks of one simulation; they differ only in the dynamics of the standardized "
         r"return $z_t$: martingale (SYN-RW), AR(1) with coefficient 0.10 (SYN-AR) and a threshold dynamic with "
         r"zero linear autocorrelation (SYN-TAR). Oracle: the conditional-mean forecast computed from the "
         r"data-generating process. Panel A: the grid of the main experiment ($L = 96$, $H = 1$, learning rate "
         r"$10^{-3}$, dropout 0.2), median Theil's $U$ over three seeds with the range in brackets; Gain: share of "
         r"the oracle's reduction of the squared error over persistence that the configuration recovers (median; "
         r"negative when worse than persistence; not defined on SYN-RW, where the oracle is persistence). Panel B: the anchored Transformer retrained with other learning "
         r"rates and dropout. B/W: runs significantly better / worse than persistence by the Diebold-Mariano test "
         r"(Harvey correction, Holm adjustment over all " + str(len(runs)) + r" runs of the table).}",
         r"\label{tab:synthetic}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{SYN-RW} & \multicolumn{3}{c}{SYN-AR} & \multicolumn{3}{c}{SYN-TAR} \\"
         r" \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Operator & Backbone & $U$ & Gain & B/W & $U$ & Gain & B/W & $U$ & Gain & B/W \\", r"\midrule",
         r"\multicolumn{2}{l}{Oracle} & " + " & ".join(
             (f"{oraculo[s]['U']:.4f} & -- & --" if s == "SYNRWUSDT" else f"{oraculo[s]['U']:.4f} & 1 & --") for s, _ in SERIES) + r" \\", r"\midrule",
         r"\multicolumn{11}{l}{\emph{A. Main grid (learning rate $10^{-3}$, dropout 0.2)}} \\"]
    for op, opn in OPS:
        for k, (bk, bn) in enumerate(BACKS):
            cel = []
            for s, _ in SERIES:
                q = syn.index[(syn.symbol == s) & (syn.op == op) & (syn.model == bk)]
                q = runs.loc[q]
                assert len(q) == 3, (s, op, bk, len(q))
                g = np.median(q.gain)
                gs = "--" if s == "SYNRWUSDT" else (f"{g:.2f}" if abs(g) < 10 else r"$<-10$")
                cel.append(f"{fmt_u(q.U)} {faixa(q.U)} & {gs} & {int(q.melhor.sum())}/{int(q.pior.sum())}")
            L.append((opn if k == 0 else "") + f" & {bn} & " + " & ".join(cel) + r" \\")
        L.append(r"\addlinespace" if op != "anchored" else r"\midrule")
    L.append(r"\multicolumn{11}{l}{\emph{B. Anchored Transformer, learning rate $\times$ dropout}} \\")
    for lr in (1e-3, 1e-4):
        for dr in (0.2, 0.0):
            cel = []
            for s, _ in SERIES:
                q = runs[(runs.painel == "B") & (runs.symbol == s) & (runs.lr == lr) & (runs.dropout == dr)]
                if len(q) == 0:
                    cel.append("-- & -- & --")
                    continue
                g = np.median(q.gain)
                gs = "--" if s == "SYNRWUSDT" else f"{g:.2f}"
                cel.append(f"{fmt_u(q.U)} {faixa(q.U)} & {gs} & {int(q.melhor.sum())}/{int(q.pior.sum())}")
            lrs = r"$10^{-3}$" if lr == 1e-3 else r"$10^{-4}$"
            L.append(f"\\multicolumn{{2}}{{l}}{{lr {lrs}, dropout {dr:g}}} & " + " & ".join(cel) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    open(os.path.join(a.out, "tables", "tab_synthetic.tex"), "w").write("\n".join(L) + "\n")

    resumo = runs.groupby(["painel", "symbol", "op", "model", "lr", "dropout"]).agg(
        U_med=("U", "median"), U_min=("U", "min"), U_max=("U", "max"), gain=("gain", "median"),
        melhor=("melhor", "sum"), pior=("pior", "sum"), n=("U", "size"))
    pd.set_option("display.width", 200)
    print(resumo.to_string())

    # ---------------- codificacao posicional
    pe = carregar(os.path.join(a.grid, "revisao_transformer_pe"))
    # semente 1482563973 esta na grade principal; as outras quatro em artigo1_sementes_H1(_linear)
    reais = pd.concat([carregar(os.path.join(a.grid, g)) for g in
                       ("artigo1_principal_H1", "artigo1_sementes_H1", "artigo1_sementes_H1_linear")])
    reais = reais[reais.seed.isin(SEEDS3)]
    base = reais[reais.model == "transformer"]
    T = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\caption{Transformer without and with sinusoidal positional encoding, $H = 1$, $L = 96$, the same three "
         r"seeds: median Theil's $U$ over seeds.}",
         r"\label{tab:pe}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Global Z} & \multicolumn{2}{c}{Window Z} & \multicolumn{2}{c}{Anchored} \\"
         r" \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Asset & none & sin. & none & sin. & none & sin. \\", r"\midrule"]
    pe_res = []
    for s in ASSETS + ["all"]:
        cel = []
        for op, _ in OPS:
            v0 = base[(base.op == op) & ((base.symbol == s) | (s == "all"))].U
            v1 = pe[(pe.op == op) & ((pe.symbol == s) | (s == "all"))].U
            assert len(v1) == (12 if s == "all" else 3) and len(v0) == len(v1), (s, op, len(v0), len(v1))
            cel += [fmt_u(v0), fmt_u(v1)]
            pe_res.append(dict(symbol=s, op=op, U_none=np.median(v0), U_pe=np.median(v1)))
        if s == "all":
            T.append(r"\midrule")
        T.append(("All (median)" if s == "all" else s.replace("USDT", "")) + " & " + " & ".join(cel) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(os.path.join(a.out, "tables", "tab_pe.tex"), "w").write("\n".join(T) + "\n")
    pe_df = pd.DataFrame(pe_res)
    print(pe_df.to_string())
    # ordem entre operadores por ativo e semente
    for nome, df in (("sem PE", base), ("com PE", pe)):
        piv = df.pivot_table(index=["symbol", "seed"], columns="op", values="U")
        print(nome, "anc<janela<global em", int(((piv.anchored < piv.window) & (piv.window < piv["global"])).sum()),
              "de", len(piv))

    # ---------------- ablacao da escala
    ab = carregar(os.path.join(a.grid, "revisao_ablacao_escala"))
    anc = reais[reais.op == "anchored"]
    S = [r"\begin{table}[t]", r"\centering", r"\footnotesize",
         r"\caption{Ablation of the scale: anchor at the last price with scale $|p_t|$ (relative-to-last) "
         r"against the anchored scale $|p_t|\,\sigma_W\sqrt{h}$, $H = 1$, $L = 96$, the same three seeds; median "
         r"Theil's $U$ over seeds.}",
         r"\label{tab:scaleabl}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{LSTM} & \multicolumn{2}{c}{Transformer} & \multicolumn{2}{c}{Linear} \\"
         r" \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Asset & $|p_t|$ & $|p_t|\sigma_W\sqrt{h}$ & $|p_t|$ & $|p_t|\sigma_W\sqrt{h}$ & $|p_t|$ & $|p_t|\sigma_W\sqrt{h}$ \\",
         r"\midrule"]
    ab_res = []
    for s in ASSETS + ["all"]:
        cel = []
        for bk, _ in BACKS:
            v0 = ab[(ab.model == bk) & ((ab.symbol == s) | (s == "all"))].U
            v1 = anc[(anc.model == bk) & ((anc.symbol == s) | (s == "all"))].U
            assert len(v0) == (12 if s == "all" else 3) and len(v1) == len(v0), (s, bk, len(v0), len(v1))
            cel += [fmt_u(v0), fmt_u(v1)]
            ab_res.append(dict(symbol=s, model=bk, U_rel=np.median(v0), U_anc=np.median(v1),
                               rel_min=min(v0), rel_max=max(v0), anc_min=min(v1), anc_max=max(v1)))
        if s == "all":
            S.append(r"\midrule")
        S.append(("All (median)" if s == "all" else s.replace("USDT", "")) + " & " + " & ".join(cel) + r" \\")
    S += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(os.path.join(a.out, "tables", "tab_scale_ablation.tex"), "w").write("\n".join(S) + "\n")
    print(pd.DataFrame(ab_res).to_string())

    # ---------------- Transformer ancorado com lr=1e-4 nos precos (revisao_transformer_reais_lr1e4)
    # Numeros citados no fim da Sec. 7.7, na discussao e nas limitacoes (sem tabela). DM vs persistencia do
    # metrics.json de cada execucao (Newey-West, correcao de Harvey), Holm sobre as 24 execucoes da grade.
    lr4_dir = os.path.join(a.grid, "revisao_transformer_reais_lr1e4")
    if os.path.isdir(lr4_dir):
        lr4 = carregar(lr4_dir)
        dmv = []
        for rid in lr4.run_id:
            d = json.load(open(os.path.join(lr4_dir, rid, "metrics.json")))["baselines"]["dm_model_vs_persistence"]
            dmv.append((d["dm_stat"], d["p_value"]))
        lr4["dm"], lr4["p"] = zip(*dmv)
        assert len(lr4) == 24 and set(lr4.op) == {"anchored"} and set(lr4.lr) == {1e-4}, lr4[["op", "lr"]]
        lr4["p_holm"] = holm(lr4["p"].to_numpy())
        lr4["melhor"], lr4["pior"] = (lr4.p < 0.05) & (lr4.dm < 0), (lr4.p < 0.05) & (lr4.dm > 0)
        lr4["melhor_holm"], lr4["pior_holm"] = (lr4.p_holm < 0.05) & (lr4.dm < 0), (lr4.p_holm < 0.05) & (lr4.dm > 0)
        ref = base[base.op == "anchored"].groupby("symbol").U.median().rename("U_lr1e3")
        por_ativo = lr4.groupby(["dropout", "symbol"]).U.median().unstack(0).join(ref)
        print("\n== Transformer ancorado, lr=1e-4, precos: U mediano por ativo (coluna U_lr1e3 = grade principal)")
        print(por_ativo.to_string())
        res = lr4.groupby("dropout").agg(n=("U", "size"), abaixo=("U", lambda u: int((u < 1).sum())),
                                         U_min=("U", "min"), U_max=("U", "max"), melhor=("melhor", "sum"),
                                         pior=("pior", "sum"), melhor_holm=("melhor_holm", "sum"),
                                         pior_holm=("pior_holm", "sum"))
        print(res.to_string())
        os.makedirs(os.path.join(a.out, "dados"), exist_ok=True)
        lr4.drop(columns=["test_csv"]).to_csv(os.path.join(a.out, "dados", "transformer_reais_lr1e4.csv"), index=False)
    else:
        print("aviso: grade revisao_transformer_reais_lr1e4 ausente; secao do Transformer real com lr=1e-4 pulada")


if __name__ == "__main__":
    main()
