"""Reconstroi grid_summary.json de uma grade interrompida (queda de energia) para que
run_grid.py --rerun-failed refaca so as combinacoes sem execucao completa.
Execucoes completas = pastas com metrics.json; pastas parciais vao para
results/grid/_interrompidos/<grid>_<data>/. Uso: python reconstruir_summary.py <grid_id> [--aplicar]"""
import json, os, sys, glob, shutil
from datetime import datetime
sys.path.insert(0, os.getcwd())
from services.model_service import ModelService

gid, aplicar = sys.argv[1], "--aplicar" in sys.argv
root = os.path.join("results", "grid", gid)
root_abs = os.path.abspath(root)
unified = {k: v for k, v in json.load(open(os.path.join("configs", "artigos", gid + ".json"))).items() if not k.startswith("_")}
svc = ModelService()
_, grid = svc._split_unified_grid_config(unified)
combos = list(svc._cartesian_product(grid or {}))
chaves = sorted({k for c in combos for k in c})

feitos, parciais = {}, []
for d in sorted(glob.glob(os.path.join(root, "*", ""))):
    rid = os.path.basename(os.path.dirname(d))
    if rid.startswith("_"):
        continue
    if not os.path.exists(os.path.join(d, "metrics.json")):
        parciais.append(rid); continue
    cfg = json.load(open(os.path.join(d, "provenance.json")))["config"]
    low = {k.lower(): v for k, v in cfg.items()}
    params = {k: low[k.lower()] for k in chaves}
    assert params in combos, (rid, params)
    key = json.dumps(params, sort_keys=True)
    assert key not in feitos, ("duplicada", rid, feitos.get(key))
    feitos[key] = (rid, params, d)

recs = []
for c in combos:
    key = json.dumps(c, sort_keys=True)
    mt = c.get("MODEL_TYPE")
    base = {"params": c, "framework": "keras", "model_type": mt, "score_on": "validation", "score_name": "rmse"}
    if key in feitos:
        rid, _, d = feitos[key]
        m = json.load(open(os.path.join(d, "metrics.json")))
        da = os.path.join(root_abs, rid)
        model = glob.glob(os.path.join(da, "models", "*.keras"))
        csvp = [p for p in glob.glob(os.path.join(da, "csv", "results_*.csv")) if "_val_" not in p]
        recs.append(dict(base, run_id=rid, score_value=svc.extrair_score(m, "rmse", "validation"),
                         model_path=model[0] if model else None, csv_path=csvp[0] if csvp else None,
                         metrics_path=os.path.join(da, "metrics.json"), metrics_readable=m.get("readable", {})))
    else:
        recs.append(dict(base, run_id=None, score_value=float("inf"), model_path=None, csv_path=None,
                         metrics_path=None, metrics_readable={"error": "interrompida por queda de energia em 2026-11-05; summary reconstruido"}))
ok = [r for r in recs if r["run_id"]]
print(f"{gid}: {len(combos)} combinacoes, {len(ok)} completas, {len(combos)-len(ok)} a refazer; parciais: {parciais}")
for r in recs:
    if not r["run_id"]:
        print("  refazer", r["params"])
if aplicar:
    assert not os.path.exists(os.path.join(root, "grid_summary.json"))
    dst = os.path.join("results", "grid", "_interrompidos", f"{gid}_{datetime.now():%Y%m%d}_parciais")
    os.makedirs(dst, exist_ok=True)
    for rid in parciais:
        shutil.move(os.path.join(root, rid), os.path.join(dst, rid))
    best = min(ok, key=lambda r: r["score_value"]) if ok else None
    json.dump({"grid_id": gid, "score": "rmse", "score_on": "validation", "best": best, "summary": recs,
               "_reconstruido": {"em": datetime.now().isoformat(timespec="seconds"),
                                 "motivo": "queda de energia em 2026-11-05 22:38 UTC interrompeu a grade",
                                 "parciais_movidos_para": dst}},
              open(os.path.join(root, "grid_summary.json"), "w"), indent=4)
    print("grid_summary.json escrito; parciais em", dst)
