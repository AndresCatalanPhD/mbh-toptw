"""Run MILP, CG and CG-TS on the extended Chilean case study on your own computer.

Requirements: Python 3.10+, numpy, pandas, gurobipy (pip install gurobipy numpy pandas) and a full Gurobi licence
(the academic WLS licence: put gurobi.lic in your home folder, or set GRB_LICENSE_FILE).

    python run_case_large.py            # takes up to about 2.5 hours; finished runs are skipped if you run it again

Result: folder ../results_case_large and the file ../mbh_caso_ampliado_resultados.zip (send it back).
"""
import json, os, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd
import gurobipy as gp
from mbh_core import write_instance
from mbh_experiments import Campaign, MODEL_VERSION
import mbh_instances

OUT = os.path.join(HERE, '..', 'results_case_large')
os.makedirs(OUT + '/instances/real', exist_ok=True); os.makedirs(OUT + '/tables', exist_ok=True)
inst = mbh_instances.build_large_real_instance(name='real_chile_large')
PATH = OUT + '/instances/real/real_chile_large'
write_instance(inst, PATH); json.dump(inst.meta, open(PATH + '_meta.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
mbh_instances.real_instance_tables(inst, OUT + '/tables')
print(f'nodes {inst.V}, bases {inst.D}, aircraft {inst.R}, total score {inst.score.sum():.0f}', flush=True)

ENV = gp.Env(); ENV.setParam('OutputFlag', 0)
HOST = f'pc-{os.cpu_count()}cpu'
RES = Campaign(OUT + '/results', env=ENV, threads=0, host=HOST)
for mth in ['CG-TS', 'CG', 'MILP']:
    t0 = time.time(); print(f'{time.strftime("%H:%M")} running {mth} (up to about 1 hour)...', flush=True)
    row = RES.run('real', PATH, mth, 3600.0, sp_time=60.0, final_mip_time=600.0)
    print('   already done' if row is None else f"   value={row.get('value')} bound={row.get('bound')} time={row.get('time'):.1f}s status={row.get('status')}", flush=True)

d = pd.read_csv(OUT + '/results/runs.csv')
L = [f"MBH-TOPTW caso ampliado | {time.strftime('%Y-%m-%d %H:%M')} | {HOST} | Gurobi {gp.gurobi.version()} | model v{MODEL_VERSION}",
     d[['method', 'value', 'bound', 'gap', 'time', 'status', 'proved', 'iterations', 'n_columns', 'lp_bound', 'nodes', 'n_vars', 'n_constrs', 'feasible']].to_string(index=False)]
open(OUT + '/RESUMEN.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
z = shutil.make_archive(os.path.join(HERE, '..', 'mbh_caso_ampliado_resultados'), 'zip', OUT)
print('\nsend this file:', os.path.abspath(z))
