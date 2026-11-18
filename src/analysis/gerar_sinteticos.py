"""Series horarias sinteticas com sinal conhecido (resposta ao revisor: "nada bate a persistencia").

Cada serie tem o mesmo calendario das series reais (2017-08-18 a 2024-11-11, horario), a mesma
volatilidade GARCH(1,1) com inovacoes t(4) e o mesmo caminho de choques (numeros aleatorios
comuns): as series diferem SO pela dinamica do retorno padronizado z_t = r_t / sigma_t.

  SYNRWUSDT   z_t = eta_t                                   (martingale: persistencia e otima)
  SYNARUSDT   z_t = 0.10 z_{t-1} + c eta_t                  (AR linear, R2 teorico 1%)
  SYNTARUSDT  z_t = m(z_{t-1}) + c eta_t,  m(z) = +0.30 z se |z|<1, -0.0718 z se |z|>=1
                                                            (nao linear; autocorrelacao linear ~0, R2 ~2%)
  SYNBRKUSDT  z_t = phi_t z_{t-1} + c eta_t, phi = +0.25 ate 2024-01-01, -0.25 depois
                                                            (quebra na dinamica com escala inalterada)

r_t = mu + sigma_t z_t, preco = 1000 exp(cumsum r). mu da um crescimento de ~50x no periodo,
como BTC. OHLCV: open = close anterior; high/low = extremos de open/close com folga |N(0, sigma/2)|;
volume lognormal fracamente ligado a |z| (sem informacao sobre o futuro).

Grava em price_history (source='synthetic', exchange='SYNTH', currency='USDT', interval='1h') e,
para a analise, results/sinteticos/<SYM>.csv com sigma_t, z_t e a previsao oraculo do proximo close
(E[p_{t+1} | F_t] com sigma_{t+1} conhecido em t, aproximada por p_t exp(mu + sigma_{t+1} m(z_t))).

Uso (no servidor, de src/):  ../venv/bin/python analysis/gerar_sinteticos.py [--dry] [--seed 20261118]
Remover: DELETE FROM price_history WHERE source='synthetic';
"""
import argparse
import json
import os
import sys
import uuid

import numpy as np
import pandas as pd

INICIO, FIM = "2017-08-18 00:00:00", "2024-11-11 23:00:00"
QUEBRA = "2024-01-01 00:00:00"
VOL_HORA = 0.008          # vol incondicional por hora
ALFA, BETA = 0.08, 0.90   # GARCH(1,1)
GL_T = 4                  # graus de liberdade das inovacoes
# K_TAR zera a autocorrelacao linear de z sob t(4): 0.30*E[z^2;|z|<1]/E[z^2;|z|>=1] (Monte Carlo 4e6)
K_TAR = 0.0718


def m_rw(z, t):
    return 0.0 * z


def m_ar(z, t):
    return 0.10 * z


def m_tar(z, t):
    return np.where(np.abs(z) < 1.0, 0.30 * z, -K_TAR * z)


def fabrica_brk(i_quebra):
    def m(z, t):
        return (0.25 if t < i_quebra else -0.25) * z
    return m


def simular(n, seed, ts):
    rng = np.random.default_rng(seed)
    eta = rng.standard_t(GL_T, size=n) / np.sqrt(GL_T / (GL_T - 2))   # variancia 1
    folga = np.abs(rng.normal(size=(n, 2)))
    vol_ruido = rng.normal(size=n)
    omega = VOL_HORA ** 2 * (1 - ALFA - BETA)
    mu = np.log(50.0) / n
    i_quebra = int(np.searchsorted(ts.values, np.datetime64(QUEBRA)))
    dgps = {"SYNRWUSDT": m_rw, "SYNARUSDT": m_ar, "SYNTARUSDT": m_tar, "SYNBRKUSDT": fabrica_brk(i_quebra)}
    saida = {}
    for sym, m in dgps.items():
        # variancia da parte previsivel ~ E[m(z)^2]; c escala a inovacao p/ manter Var(z)~1
        var_prev = {"SYNRWUSDT": 0.0, "SYNARUSDT": 0.01, "SYNTARUSDT": 0.0215, "SYNBRKUSDT": 0.0625}[sym]
        c = np.sqrt(1 - var_prev)
        z = np.zeros(n); sig = np.zeros(n); r = np.zeros(n); mz = np.zeros(n)
        s2 = VOL_HORA ** 2
        eps_prev = 0.0
        for t in range(n):
            s2 = omega + ALFA * eps_prev ** 2 + BETA * s2 if t > 0 else s2
            sig[t] = np.sqrt(s2)
            mz[t] = float(m(np.array(z[t - 1]), t)) if t > 0 else 0.0
            z[t] = mz[t] + c * eta[t]
            eps_prev = sig[t] * z[t]
            r[t] = mu + eps_prev
        close = 1000.0 * np.exp(np.cumsum(r))
        open_ = np.concatenate([[1000.0], close[:-1]])
        hi = np.maximum(open_, close) * np.exp(folga[:, 0] * sig / 2)
        lo = np.minimum(open_, close) * np.exp(-folga[:, 1] * sig / 2)
        vol = np.exp(10 + 0.5 * np.abs(z) + 0.3 * vol_ruido)
        # previsao oraculo do close de t+1 feita em t: sigma_{t+1} e m(z_t) sao F_t-mensuraveis
        sig_next = np.sqrt(omega + ALFA * (sig * z) ** 2 + BETA * sig ** 2)
        m_next = np.array([float(m(np.array(z[t]), t + 1)) for t in range(n)])
        oraculo = close * np.exp(mu + sig_next * m_next)
        saida[sym] = pd.DataFrame({"timestamp": ts, "open": open_, "high": hi, "low": lo, "close": close,
                                   "volume": vol, "sigma": sig, "z": z, "oracle_next_close": oraculo})
    return saida, {"mu": mu, "omega": omega, "i_quebra": i_quebra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    ts = pd.Series(pd.date_range(INICIO, FIM, freq="h"))
    series, par = simular(len(ts), a.seed, ts)
    os.makedirs("results/sinteticos", exist_ok=True)
    resumo = {"seed": a.seed, "inicio": INICIO, "fim": FIM, "quebra": QUEBRA, "vol_hora": VOL_HORA,
              "garch": [ALFA, BETA], "gl_t": GL_T, **par, "series": {}}
    for sym, df in series.items():
        df.to_csv(f"results/sinteticos/{sym}.csv", index=False)
        n70 = int(0.7 * len(df))
        resumo["series"][sym] = {
            "n": len(df), "close_ini": float(df.close.iloc[0]), "close_fim": float(df.close.iloc[-1]),
            "max_treino_70": float(df.close.iloc[:n70].max()), "max_teste": float(df.close.iloc[int(0.85 * len(df)):].max()),
            "acf1_z": float(np.corrcoef(df.z[1:], df.z[:-1])[0, 1]),
            "acf1_ret": float(np.corrcoef(np.diff(np.log(df.close))[1:], np.diff(np.log(df.close))[:-1])[0, 1]),
        }
    json.dump(resumo, open("results/sinteticos/resumo.json", "w"), indent=2)
    print(json.dumps(resumo, indent=2))
    if a.dry:
        return
    sys.path.insert(0, os.getcwd())
    from database.model_nocapital import PriceHistory
    from database.model_base import db
    with db.atomic():
        PriceHistory.delete().where(PriceHistory.source == "synthetic").execute()
        for sym, df in series.items():
            linhas = [dict(id=str(uuid.uuid4()), symbol=sym, timestamp=t.to_pydatetime(), open=o, high=h, low=l,
                           close=c, volume=v, interval="1h", source="synthetic", currency="USDT", exchange="SYNTH")
                      for t, o, h, l, c, v in zip(df.timestamp, df.open, df.high, df.low, df.close, df.volume)]
            for i in range(0, len(linhas), 5000):
                PriceHistory.insert_many(linhas[i:i + 5000]).execute()
            print(sym, len(linhas), "linhas inseridas")


if __name__ == "__main__":
    main()
