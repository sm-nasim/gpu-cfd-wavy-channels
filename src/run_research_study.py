"""Run the five-placement, three-power study with isolated manifests."""
import subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
plan=json.loads((ROOT/'cases/research_gap_study_plan.json').read_text())
layouts='straight,I,'+','.join(r['name'] for r in plan['layouts'])
for label in ['middle','low','high']:
    budget=next(b for b in plan['power_budgets'] if b['label']==label)
    report=ROOT/'results/research_study'/label;report.mkdir(parents=True,exist_ok=True)
    command=[str(ROOT/'.venv/bin/python'),str(ROOT/'src/run_placement_extension.py'),
             '--power',str(budget['power_hat']),'--grids','200x32,400x64',
             '--layouts',layouts,'--report-dir',str(report)]
    with (report/'run.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Completed budget',label,flush=True)
