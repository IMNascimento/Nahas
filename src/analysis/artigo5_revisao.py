#!/usr/bin/env python
"""
Artigo 5 -- analises da revisao sobre as predicoes ja salvas (sem GPU).

    python analysis/artigo5_revisao.py --grid results/streaming/artigo5_fluxo --res results/artigo5_revisao --out <pasta>

1. Monitor sobre o diferencial de perda d_t = ((y-yhat)^2 - (y-y_last)^2) / s_t^2 (modelo contra persistencia),
   CUSUM unilateral superior calibrado na validacao para ARL0 = 720 h, ao lado do monitor de z.
2. Deterioracao injetada com verdade conhecida nas previsoes congeladas da politica D (uma semente por
   ativo x backbone): a partir de t0, yhat' = yhat + s_t (delta + sigma eps). Atraso ate o alarme e taxa de
   deteccao em 720 h de seis detectores no mesmo fluxo, todos calibrados para o mesmo ARL0 na validacao:
   CUSUM em z (o do artigo), CUSUM em z^2 (escala), Page-Hinkley, ADWIN, DDM (excedencias |z|>1,96) e
   CUSUM no diferencial de perda.
3. Testes pareados: DM (Newey-West, Harvey) de E, B_anch e E_per contra D por configuracao, com Holm;
   Wilcoxon e teste do sinal entre as 24 configuracoes; permutacao das datas dos eventos (estatistica:
   fracao de pares evento x execucao com alarme em 72 h) e mediana de Kaplan-Meier com censura.
4. Sensibilidade dos monitores passivos (A e D) a k em {0,25; 0,5; 1} e ARL0 em {360, 720, 1440}.
5. Diagnostico do U ~ 24 do LSTM sob escala global (politica A): inclinacao do previsto sobre o ultimo preco,
   vies, correlacao erro x nivel, nivel padronizado pelo scaler do treino, na validacao e na simulacao.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from artigo5_tabelas import ASSET, EVENTOS_COMUNS, EVENTOS_ETH, km_mediana, tabelas_largas  # noqa: E402
from artigo1_tabelas import MODEL, fnum, tabela  # noqa: E402
from utils.baselines import diebold_mariano  # noqa: E402

MODELS = ["lstm", "transformer"]
ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
SEED0 = 1482563973
ARL0 = 720
T0_SIM, T1_SIM = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-11-11 23:00")


def eventos(sym):
    return EVENTOS_COMUNS + (EVENTOS_ETH if sym == "ETHUSDT" else [])


def run_dir(grid, sym, model, pol, seed):
    return os.path.join(grid, f"{sym}_{model}_{pol}_{seed}")


def init_dir(grid, sym, model, norm, seed):
    return os.path.join(grid, f"init_{sym}_{model}_{norm}_{seed}")


def validacao(grid, sym, model, norm, seed):
    """Fatia de validacao do monitor (a ultima particao do treino inicial): z e diferencial de perda."""
    info = json.load(open(os.path.join(init_dir(grid, sym, model, norm, seed), "streaming_init.json")))
    v = pd.read_csv(info["val_csv"], parse_dates=["timestamp"]).sort_values("timestamp")
    contig = v.timestamp.diff().dt.total_seconds().eq(3600)
    y, yh, s = v.real_value.values, v.predicted_value.values, v.scale.values
    ylast = np.r_[np.nan, y[:-1]]
    z = (y - yh) / s
    zp = (y - ylast) / s
    d = z ** 2 - zp ** 2
    ok = contig.values
    return z[ok], d[ok], info["cusum"]


# ---------------------------------------------------------------- detectores (estado incremental)
class Cusum2:
    def __init__(self, thr, k=0.5):
        self.h, self.k = thr, k
        self.reset()

    def reset(self):
        self.p = self.m = 0.0

    def update(self, x):
        self.p = max(0.0, self.p + x - self.k)
        self.m = max(0.0, self.m - x - self.k)
        if max(self.p, self.m) > self.h:
            self.reset()
            return True
        return False


class CusumUp:
    def __init__(self, thr, k=0.5):
        self.h, self.k = thr, k
        self.reset()

    def reset(self):
        self.p = 0.0

    def update(self, x):
        self.p = max(0.0, self.p + x - self.k)
        if self.p > self.h:
            self.reset()
            return True
        return False


class PageHinkley:
    """Page-Hinkley bilateral sobre a media corrente (Page 1954; forma usada em fluxos de dados)."""

    def __init__(self, thr, delta=0.25):
        self.lam, self.delta = thr, delta
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.mu = self.md = 0.0
        self.minu = self.maxd = 0.0

    def update(self, x):
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.mu += x - self.mean - self.delta
        self.md += x - self.mean + self.delta
        self.minu = min(self.minu, self.mu)
        self.maxd = max(self.maxd, self.md)
        if self.mu - self.minu > self.lam or self.maxd - self.md > self.lam:
            self.reset()
            return True
        return False


class Adwin:
    """ADWIN (Bifet & Gavalda 2007) com o limiar de Bernstein para variaveis nao limitadas; janela ate 2000
    observacoes, cortes testados a cada `passo` pontos. Alarme quando a janela e cortada."""

    def __init__(self, thr, wmax=2000, passo=8, check=4):
        self.delta, self.wmax, self.passo, self.check = thr, wmax, passo, check
        self.reset()

    def reset(self):
        self.w = []
        self.t = 0

    def update(self, x):
        self.w.append(x)
        if len(self.w) > self.wmax:
            self.w.pop(0)
        self.t += 1
        n = len(self.w)
        if n < 64 or self.t % self.check:
            return False
        a = np.asarray(self.w)
        cs = np.cumsum(a)
        n0 = np.arange(32, n - 31, self.passo)
        if len(n0) == 0:
            return False
        n1 = n - n0
        mu0 = cs[n0 - 1] / n0
        mu1 = (cs[-1] - cs[n0 - 1]) / n1
        var = a.var()
        m = 1.0 / (1.0 / n0 + 1.0 / n1)
        dl = math.log(2.0 * math.log(n) / self.delta)
        eps = np.sqrt(2.0 / m * var * dl) + 2.0 / (3.0 * m) * dl
        cortes = np.nonzero(np.abs(mu0 - mu1) > eps)[0]
        if len(cortes):
            self.w = self.w[int(n0[cortes[-1]]):]
            return True
        return False


class DDM:
    """DDM (Gama et al. 2004) sobre o indicador de erro |z| > 1,96; alarme quando p + s >= p_min + c s_min."""

    def __init__(self, thr):
        self.c = thr
        self.reset()

    def reset(self):
        self.n = 0
        self.k = 0
        self.pmin = self.smin = np.inf
        self.best = np.inf

    def update(self, x):
        self.n += 1
        self.k += int(abs(x) > 1.96)
        p = self.k / self.n
        s = math.sqrt(max(p * (1 - p), 1e-12) / self.n)
        if self.n < 30:
            return False
        if p + s < self.best:
            self.best, self.pmin, self.smin = p + s, p, s
        if p + s >= self.pmin + self.c * self.smin:
            self.reset()
            return True
        return False


DETECTORES = {
    # nome: (classe, estatistica consumida, limites da bissecao, crescente=limiar maior -> menos alarmes)
    "CUSUM $z$": (Cusum2, "z", (0.5, 200.0)),
    "CUSUM $z^2$": (CusumUp, "z2", (0.5, 400.0)),
    "Page--Hinkley": (PageHinkley, "z", (1.0, 400.0)),
    "ADWIN": (Adwin, "z", (1e-12, 0.5)),          # delta: menor -> menos alarmes
    "DDM": (DDM, "z", (1.0, 30.0)),
    "CUSUM loss diff.": (CusumUp, "d", (0.5, 400.0)),
}


def correr(det, x):
    """Indices de alarme de um detector sobre a serie x (com reinicio apos cada alarme)."""
    det.reset()
    return [t for t, v in enumerate(x) if det.update(v)]


def bootstrap(z, n_sim, horizonte, bloco, rng):
    m = len(z)
    out = np.empty((n_sim, horizonte))
    for i in range(n_sim):
        st = rng.integers(0, m - bloco + 1, size=int(np.ceil(horizonte / bloco)))
        out[i] = np.concatenate([z[s:s + bloco] for s in st])[:horizonte]
    return out


def arl(cls, series, thr):
    hz = series.shape[1]
    comp = []
    for x in series:
        d = cls(thr)
        a = next((t for t, v in enumerate(x) if d.update(v)), None)
        comp.append(a + 1 if a is not None else hz)
    return float(np.mean(comp))


def calibrar(nome, ref, rng, n_sim=60, hz=3600):
    """Bissecao (em escala log) no limiar de cada detector para ARL0 ~ 720 h nas series bootstrap da validacao."""
    cls, _, (lo, hi) = DETECTORES[nome]
    series = bootstrap(ref, n_sim, hz, 24, rng)
    inverso = nome == "ADWIN"
    a_lo, a_hi = arl(cls, series, lo), arl(cls, series, hi)
    alvo_ok = (a_hi >= ARL0) if not inverso else (a_lo >= ARL0)
    if not alvo_ok:
        return (hi if not inverso else lo), (a_hi if not inverso else a_lo), False
    thr, a = (hi, a_hi) if not inverso else (lo, a_lo)
    for _ in range(14):
        mid = math.sqrt(lo * hi)
        am = arl(cls, series, mid)
        if abs(am - ARL0) / ARL0 < 0.07:
            return mid, am, True
        sobe = am < ARL0
        if inverso:
            sobe = not sobe
        if sobe:
            lo = mid
        else:
            hi = mid
        thr, a = mid, am
    return thr, a, abs(a - ARL0) / ARL0 < 0.15


def padronizar(x, ref):
    return (x - ref.mean()) / ref.std()


def estatisticas(z, d, zref, dref):
    z2ref = padronizar(zref, zref) ** 2
    return {"z": padronizar(z, zref),
            "z2": (padronizar(z, zref) ** 2 - z2ref.mean()) / z2ref.std(),
            "d": padronizar(d, dref)}


# ---------------------------------------------------------------- 1+2: monitor do diferencial e injecao
def experimento_detectores(grid, res, rng):
    linhas_cal, linhas_inj, linhas_base = [], [], []
    tipos = [("bias 0.25", 0.25, 0.0), ("bias 0.5", 0.5, 0.0), ("bias 1.0", 1.0, 0.0),
             ("noise 0.5", 0.0, 0.5), ("noise 1.0", 0.0, 1.0)]
    for sym in ASSETS:
        for model in MODELS:
            zr, dr, _ = validacao(grid, sym, model, "anchored", SEED0)
            refs = estatisticas(zr, dr, zr, dr)
            p = pd.read_csv(os.path.join(run_dir(grid, sym, model, "D", SEED0), "predictions.csv"),
                            parse_dates=["timestamp"])
            y, yh, yl, s = p.y.values, p.y_hat.values, p.y_last.values, p.scale.values
            thr = {}
            for nome, (_, chave, _) in DETECTORES.items():
                t, a, ok = calibrar(nome, refs[chave], rng)
                thr[nome] = t
                linhas_cal.append({"symbol": sym, "model": model, "detector": nome, "thr": t, "arl0": a, "ok": ok})
            # linha de base: sem injecao, alarmes por 720 h e reacao aos eventos de mercado
            st0 = estatisticas((y - yh) / s, ((y - yh) / s) ** 2 - ((y - yl) / s) ** 2, zr, dr)
            hs = (p.timestamp.values.astype("datetime64[h]").astype(np.int64))
            for nome, (cls, chave, _) in DETECTORES.items():
                al = np.array(correr(cls(thr[nome]), st0[chave]))
                ta = hs[al] if len(al) else np.array([], dtype=np.int64)
                ev = []
                for data, _ in eventos(sym):
                    h0 = np.datetime64(pd.Timestamp(data), "h").astype(np.int64)
                    j = np.searchsorted(ta, h0)
                    ev.append(j < len(ta) and ta[j] - h0 <= 72)
                linhas_base.append({"symbol": sym, "model": model, "detector": nome,
                                    "alarms_per_720h": len(al) / (len(p) / 720), "events_72h": float(np.mean(ev))})
            # injecao
            n = len(p)
            onsets = np.sort(rng.integers(720, n - 720, 30))
            eps = rng.standard_normal(n)
            for tipo, delta, sig in tipos:
                for t0 in onsets:
                    a, b = t0 - 720, t0 + 720
                    yh2 = yh[a:b].copy()
                    yh2[720:] += s[a:b][720:] * (delta + sig * eps[a:b][720:])
                    z = (y[a:b] - yh2) / s[a:b]
                    d = z ** 2 - ((y[a:b] - yl[a:b]) / s[a:b]) ** 2
                    st = estatisticas(z, d, zr, dr)
                    for nome, (cls, chave, _) in DETECTORES.items():
                        al = [t for t in correr(cls(thr[nome]), st[chave]) if t >= 720]
                        atraso = al[0] - 720 if al else np.nan
                        linhas_inj.append({"symbol": sym, "model": model, "tipo": tipo, "t0": int(t0),
                                           "detector": nome, "atraso": atraso})
            print("detectores:", sym, model, flush=True)
    cal, inj, base = pd.DataFrame(linhas_cal), pd.DataFrame(linhas_inj), pd.DataFrame(linhas_base)
    for nome, df in [("detectores_calibracao", cal), ("detectores_injecao", inj), ("detectores_base", base)]:
        df.to_csv(os.path.join(res, f"{nome}.csv"), index=False)
    return cal, inj, base


def tab_detectores(inj, base, cal, out):
    tipos = ["bias 0.25", "bias 0.5", "bias 1.0", "noise 0.5", "noise 1.0"]
    rows = []
    for nome in DETECTORES:
        q = inj[inj.detector == nome]
        cel = []
        for tipo in tipos:
            x = q[q.tipo == tipo].atraso
            det = x.notna()
            km = km_mediana(x.fillna(720.0), det)
            cel.append(f"{100 * det.mean():.0f} / {fnum(km, 0)}")
        b = base[base.detector == nome]
        c = cal[cal.detector == nome]
        rows.append(f"{nome} & " + " & ".join(cel) +
                    f" & {b.alarms_per_720h.median():.2f} & {100 * b.events_72h.mean():.0f} & {int(c.ok.sum())}/{len(c)} \\\\")
    head = ("& \\multicolumn{3}{c}{Bias $\\delta$ (scale units)} & \\multicolumn{2}{c}{Noise $\\sigma$} & "
            "\\multicolumn{3}{c}{No injection} \\\\ \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}\n"
            "Detector & 0.25 & 0.5 & 1.0 & 0.5 & 1.0 & Alarms/720 h & Events (\\%) & Cal.")
    tabela(rows, head,
           "Detection of injected deterioration with known onset. From an onset $t_0$ the frozen anchored forecasts "
           "of policy D are replaced by $\\hat y_t + s_t(\\delta + \\sigma\\varepsilon_t)$; 30 onsets per asset and "
           "backbone (one seed), detectors started 720 h before $t_0$. Cells: percentage of onsets detected within "
           "720 h / Kaplan--Meier median delay in hours (censored at 720 h; -- when fewer than half are detected). "
           "Every detector is calibrated on the validation slice to the same in-control run length of 720 h "
           "(bootstrap in 24-h blocks); Cal.: calibrations within 15\\% of the target. No injection: alarms per "
           "720 h on the actual simulation period (median over assets and backbones) and percentage of documented "
           "market events followed by an alarm within 72 h. DDM monitors exceedances $|z_t|>1.96$; the loss "
           "differential is $d_t=((y_t-\\hat y_t)^2-(y_t-y_{t-1})^2)/s_t^2$, monitored by a one-sided CUSUM.",
           "tab:detectors", out, "lrrrrrrrr", wide=True, pos="t")


# ---------------------------------------------------------------- 3: testes pareados
def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def testes_pareados(grid, s, res):
    linhas = []
    for comp in ["E", "B_anch", "E_per", "B"]:
        for sym in ASSETS:
            for model in MODELS:
                for seed in sorted(s.seed.unique()):
                    pd_ = pd.read_csv(os.path.join(run_dir(grid, sym, model, "D", seed), "predictions.csv"),
                                      usecols=["timestamp", "y", "y_hat"])
                    pc = pd.read_csv(os.path.join(run_dir(grid, sym, model, comp, seed), "predictions.csv"),
                                     usecols=["timestamp", "y", "y_hat"])
                    m = pd_.merge(pc, on="timestamp", suffixes=("_d", "_c"))
                    r = diebold_mariano(m.y_d.values, m.y_hat_c.values, m.y_hat_d.values, lag=12)
                    rmse_c = np.sqrt(np.mean((m.y_d - m.y_hat_c) ** 2))
                    rmse_d = np.sqrt(np.mean((m.y_d - m.y_hat_d) ** 2))
                    linhas.append({"comp": comp, "symbol": sym, "model": model, "seed": seed, "dm": r["dm_stat"],
                                   "p": r["p_value"], "rel": rmse_c / rmse_d - 1})
    t = pd.DataFrame(linhas)
    t["p_holm"] = t.groupby("comp").p.transform(holm)
    t.to_csv(os.path.join(res, "dm_pareado.csv"), index=False)
    resumo = []
    for comp, q in t.groupby("comp", sort=False):
        w = stats.wilcoxon(q.rel) if (q.rel != 0).any() else None
        n_pos = int((q.rel > 0).sum())
        resumo.append({"comp": comp, "n": len(q), "pior": n_pos, "p_sinal": stats.binomtest(n_pos, len(q)).pvalue,
                       "p_wilcoxon": w.pvalue if w else np.nan, "rel_mediana": q.rel.median(),
                       "pior_holm": int(((q.p_holm < 0.05) & (q.dm > 0)).sum()),
                       "melhor_holm": int(((q.p_holm < 0.05) & (q.dm < 0)).sum())})
    r = pd.DataFrame(resumo)
    r.to_csv(os.path.join(res, "dm_pareado_resumo.csv"), index=False)
    return t, r


def tab_pareado(r, out):
    nome = {"E": "E (CUSUM fine-tuning)", "B_anch": "B$_\\mathrm{anch}$ (periodic)", "E_per": "E$_\\mathrm{per}$ (CUSUM or periodic)",
            "B": "B (global, periodic)"}
    rows = []
    for x in r.itertuples():
        rows.append(f"{nome[x.comp]} & {100 * x.rel_mediana:+.3f} & {x.pior}/{x.n} & {x.p_sinal:.1e} & "
                    f"{x.p_wilcoxon:.1e} & {x.pior_holm} & {x.melhor_holm} \\\\")
    head = ("Policy vs D & Median $\\Delta$RMSE (\\%) & Worse & $p$ sign & $p$ Wilcoxon & "
            "\\multicolumn{2}{c}{DM after Holm: worse / better}")
    tabela(rows, head,
           "Paired comparison of each policy against renormalization alone (D) over the 24 asset--backbone--seed "
           "configurations. $\\Delta$RMSE: relative difference in price RMSE over the simulation period, median "
           "over configurations; Worse: configurations where the policy has the larger RMSE. Sign and Wilcoxon "
           "signed-rank tests across configurations; per-configuration Diebold--Mariano tests on squared errors "
           "(Newey--West, 12 lags, Harvey correction) with Holm adjustment over the 24 tests of each row.",
           "tab:paired", out, "lrrrrrr", pos="t")


def permutacao_eventos(res, lat_res, rng, n_perm=10000):
    """Permuta as datas dos eventos: estatistica = fracao de pares evento x execucao (E) com alarme em 72 h."""
    al = pd.read_csv(os.path.join(lat_res, "alarms.csv"), parse_dates=["timestamp"])
    al = al[al.policy == "E"]
    h0s, h1s = np.datetime64(T0_SIM, "h").astype(np.int64), np.datetime64(T1_SIM, "h").astype(np.int64)
    linhas = []
    obs_tot, null_tot = 0.0, np.zeros(n_perm)
    n_tot = 0
    for sym in ASSETS:
        runs = [np.sort(g.timestamp.values.astype("datetime64[h]").astype(np.int64))
                for _, g in al[al.symbol == sym].groupby(["model", "seed"])]
        evs = np.array([np.datetime64(pd.Timestamp(d), "h").astype(np.int64) for d, _ in eventos(sym)])

        def frac(h0):
            tot = 0
            for ts in runs:
                j = np.searchsorted(ts, h0)
                ok = np.zeros(len(h0), bool)
                v = j < len(ts)
                ok[v] = ts[j[v]] - h0[v] <= 72
                tot += ok.sum()
            return tot / (len(runs) * len(h0))
        obs = frac(evs)
        null = np.array([frac(rng.integers(h0s, h1s - 72, len(evs))) for _ in range(n_perm)])
        linhas.append({"symbol": sym, "n_eventos": len(evs), "obs": obs, "null_mean": null.mean(),
                       "p": (1 + (null >= obs).sum()) / (1 + n_perm)})
        obs_tot += obs * len(evs)
        null_tot += null * len(evs)
        n_tot += len(evs)
    linhas.append({"symbol": "pooled", "n_eventos": n_tot, "obs": obs_tot / n_tot, "null_mean": (null_tot / n_tot).mean(),
                   "p": (1 + (null_tot >= obs_tot).sum()) / (1 + n_perm)})
    r = pd.DataFrame(linhas)
    r.to_csv(os.path.join(res, "permutacao_eventos.csv"), index=False)
    return r


# ---------------------------------------------------------------- 4: sensibilidade (monitores passivos)
def arl_vetor(series, k, h):
    n_sim, hz = series.shape
    p = np.zeros(n_sim)
    m = np.zeros(n_sim)
    primeiro = np.full(n_sim, hz, float)
    vivo = np.ones(n_sim, bool)
    for t in range(hz):
        x = series[:, t]
        p = np.maximum(0.0, p + x - k)
        m = np.maximum(0.0, m - x - k)
        dis = vivo & (np.maximum(p, m) > h)
        primeiro[dis] = t + 1
        vivo &= ~dis
        if not vivo.any():
            break
    return primeiro.mean()


def calibra_vetor(z, k, alvo, rng, h_max=500.0):
    zc = (z - z.mean()) / z.std()
    series = bootstrap(zc, 200, int(max(5 * alvo, 2000)), 24, rng)
    lo, hi = 0.5, h_max
    if arl_vetor(series, k, hi) < alvo:
        return hi, False
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        a = arl_vetor(series, k, mid)
        if abs(a - alvo) / alvo < 0.05:
            return mid, True
        lo, hi = (mid, hi) if a < alvo else (lo, mid)
    return hi, False


def sensibilidade(grid, s, res, rng):
    linhas = []
    for r in s[s.policy.isin(["A", "D"])].itertuples():
        norm = "global" if r.policy == "A" else "anchored"
        zr, _, cal = validacao(grid, r.symbol, r.model, norm, r.seed)
        p = pd.read_csv(os.path.join(run_dir(grid, r.symbol, r.model, r.policy, r.seed), "predictions.csv"),
                        usecols=["timestamp", "z"], parse_dates=["timestamp"])
        hs = p.timestamp.values.astype("datetime64[h]").astype(np.int64)
        zc = (p.z.values - zr.mean()) / zr.std()
        for k in (0.25, 0.5, 1.0):
            for alvo in (360, 720, 1440):
                h, ok = calibra_vetor(zr, k, alvo, rng)
                al = np.array(correr(Cusum2(h, k), zc), dtype=int)
                ta = hs[al] if len(al) else np.array([], dtype=np.int64)
                ev = []
                for data, _ in eventos(r.symbol):
                    h0 = np.datetime64(pd.Timestamp(data), "h").astype(np.int64)
                    j = np.searchsorted(ta, h0)
                    ev.append(j < len(ta) and ta[j] - h0 <= 72)
                linhas.append({"symbol": r.symbol, "model": r.model, "policy": r.policy, "seed": r.seed, "k": k,
                               "arl0": alvo, "h": h, "converged": ok, "alarms_per_720h": len(al) / (len(p) / 720),
                               "events_72h": float(np.mean(ev))})
        print("sensibilidade:", r.symbol, r.model, r.policy, r.seed, flush=True)
    t = pd.DataFrame(linhas)
    t.to_csv(os.path.join(res, "sensibilidade.csv"), index=False)
    return t


def tab_sensibilidade(t, out):
    rows = []
    for k in (0.25, 0.5, 1.0):
        for alvo in (360, 720, 1440):
            cel = []
            for pol in ["A", "D"]:
                q = t[(t.k == k) & (t.arl0 == alvo) & (t.policy == pol)]
                cel += [f"{q.alarms_per_720h.median():.2f}", f"{100 * q.events_72h.mean():.0f}",
                        f"{int(q.converged.sum())}/{len(q)}"]
            rows.append(f"{k:g} & {alvo} & {720 / alvo:.1f} & " + " & ".join(cel) + " \\\\")
        if k != 1.0:
            rows.append("\\midrule")
    head = ("& & Target & \\multicolumn{3}{c}{A (global, frozen)} & \\multicolumn{3}{c}{D (anchored, frozen)} \\\\ "
            "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
            "$k$ & ARL$_0$ & alarms/720 h & Alarms/720 h & Events (\\%) & Conv. & Alarms/720 h & Events (\\%) & Conv.")
    tabela(rows, head,
           "Sensitivity of the passive monitors to the CUSUM reference value $k$ and to the in-control run length "
           "used for calibration. For each of the 24 frozen runs of A and of D the threshold $h$ is recalibrated on "
           "the validation residuals (bisection up to $h=500$; Conv.: runs where the target was reached) and the "
           "monitor is replayed over the simulation period. Alarms/720 h: median over runs; Events: percentage of "
           "documented market events followed by an alarm within 72 h, mean over runs.",
           "tab:sensitivity", out, "rrrrrrrrr", pos="t")


# ---------------------------------------------------------------- 5: diagnostico do LSTM global
def diagnostico_global(grid, res):
    import joblib
    linhas = []
    for sym in ASSETS:
        for model in MODELS:
            for seed in (SEED0, 2026382952, 1710911661):
                p = pd.read_csv(os.path.join(run_dir(grid, sym, model, "A", seed), "predictions.csv"))
                info = json.load(open(os.path.join(init_dir(grid, sym, model, "global", seed), "streaming_init.json")))
                v = pd.read_csv(info["val_csv"])
                sc = joblib.load(os.path.join(info["scaler_dir"], "scaler_y.pkl"))
                mu, sd = float(np.ravel(sc.mean_)[0]), float(np.ravel(sc.scale_)[0])
                for parte, y, yh, yl in [("val", v.real_value.values[1:], v.predicted_value.values[1:],
                                          v.real_value.values[:-1]),
                                         ("sim", p.y.values, p.y_hat.values, p.y_last.values)]:
                    e = yh - y
                    b = np.polyfit(yl, yh, 1)
                    linhas.append({"symbol": sym, "model": model, "seed": seed, "parte": parte,
                                   "slope": b[0], "bias_rel": float(np.mean(e / y)),
                                   "corr_e_nivel": float(np.corrcoef(e, y)[0, 1]),
                                   "U": float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean((yl - y) ** 2))),
                                   "zlvl_min": (y.min() - mu) / sd, "zlvl_max": (y.max() - mu) / sd})
    t = pd.DataFrame(linhas)
    t.to_csv(os.path.join(res, "diagnostico_global.csv"), index=False)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="results/streaming/artigo5_fluxo")
    ap.add_argument("--lat-res", default="results/artigo5", help="saida de artigo5_tabelas.py (alarms.csv)")
    ap.add_argument("--res", default="results/artigo5_revisao")
    ap.add_argument("--out", required=True)
    ap.add_argument("--so", default="diag,pareado,perm,detect,sens")
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    so = set(a.so.split(","))
    rng = np.random.default_rng(20261118)
    s = pd.read_csv(os.path.join(a.grid, "summary.csv"))
    if "diag" in so:
        t = diagnostico_global(a.grid, a.res)
        print("\n== diagnostico da escala global (mediana por modelo e parte)\n",
              t.groupby(["model", "parte"])[["slope", "bias_rel", "corr_e_nivel", "U", "zlvl_min", "zlvl_max"]]
              .median().round(3).to_string())
        print(t[t.seed == SEED0].round(3).to_string())
    if "pareado" in so:
        _, r = testes_pareados(a.grid, s, a.res)
        print("\n== pareado contra D\n", r.round(5).to_string())
        tab_pareado(r, os.path.join(a.out, "tables", "tab_paired.tex"))
    if "perm" in so:
        print("\n== permutacao das datas dos eventos (E)\n", permutacao_eventos(a.res, a.lat_res, rng).round(4).to_string())
    if "detect" in so:
        cal, inj, base = experimento_detectores(a.grid, a.res, rng)
        tab_detectores(inj, base, cal, os.path.join(a.out, "tables", "tab_detectors.tex"))
        print("\n== calibracao\n", cal.groupby("detector")[["arl0"]].describe().round(0).to_string(), cal.ok.mean())
        print(inj.assign(det=inj.atraso.notna()).groupby(["detector", "tipo"]).det.mean().unstack().round(2).to_string())
        print(base.groupby("detector")[["alarms_per_720h", "events_72h"]].median().round(3).to_string())
    if "sens" in so:
        t = sensibilidade(a.grid, s, a.res, rng)
        tab_sensibilidade(t, os.path.join(a.out, "tables", "tab_sensitivity.tex"))
        print(t.groupby(["policy", "k", "arl0"])[["alarms_per_720h", "events_72h", "converged"]].mean().round(3).to_string())
    tabelas_largas(a.out)


if __name__ == "__main__":
    main()
