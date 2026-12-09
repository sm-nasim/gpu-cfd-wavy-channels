"""Assess predictions frozen before a new CFD operating point was run."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ml_surrogate'
m=json.loads((OUT/'independent_CFD/run_manifest.json').read_text())
assert len(m['results'])==1
actual=m['results'][0]
assert actual['layout']=='check1' and actual['nx_requested']==400
checks=json.loads((OUT/'frozen_prediction_checksums.json').read_text())
for path,digest in checks.items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
results=[]
for name,key in [('theta_peak','heated_wall_theta_max'),('theta_mean','heated_wall_theta_mean')]:
 p=json.loads((OUT/(name+'_confirmation_prediction.json')).read_text())
 error=100*abs(p['prediction']/actual[key]-1)
 results.append({'target':name,'prediction':p['prediction'],'CFD':actual[key],'error_percent':error,
                 'posterior_std':p['posterior_std'],'source_folder':actual['source_folder']})
status={'independent_point':{'delta_L':1,'power_hat':3375000,'mesh':'400x64'},
        'frozen_prediction_checksums_verified':True,'results':results,
        'scope':'Independent confirmation of a supplementary interpolation model at the same CFD mesh; not physical validation or a simulation-savings claim.'}
(OUT/'independent_confirmation.json').write_text(json.dumps(status,indent=2)+'\n')
s=json.loads((OUT/'surrogate_status.json').read_text())
lines=['# Supplementary design-surrogate evaluation','',
       'The GPU workflow is the main contribution. A small two-input Gaussian-process model was implemented and evaluated as an optional design tool. Its performance does not justify claiming it improves on simple interpolation.','',
       'Training data: five translated layouts at three power budgets, consistent 400x64 mesh. Straight and published Case I were excluded because they do not belong to the same translation family. Mesh refinements were not treated as independent physical samples. Scaling and kernel fitting used training points only in each predefined split.','',
       '| Target | Excluded design points | GP mean error | Linear interpolation mean error |','|---|---|---:|---:|']
for r in s['evaluation']:lines.append(f"| {r['target']} | {r['split']} | {r['mean_abs_relative_error_percent']:.3f}% | {r['linear_interpolation_mean_error_percent']:.3f}% |")
lines+=['','Predictions were then frozen for delta=1 and P_hat=3375000, before a new CFD case was run. The checksum verification confirms that these prediction files were not changed after observing the result.','',
        '| Target | Frozen prediction | New CFD | Difference |','|---|---:|---:|---:|']
for r in results:lines.append(f"| {r['target']} | {r['prediction']:.7f} | {r['CFD']:.7f} | {r['error_percent']:.3f}% |")
lines+=['','The model is useful only within the demonstrated scope. Excluding an entire power budget exposes weak generalization from the small dataset. Linear interpolation is the stronger baseline on those tests. No Bayesian-optimization simulation saving, calibrated physical uncertainty or globally optimal design is claimed. More CFD data or an independently assessed physical trend model would be needed before automated design selection.','',
        'GP posterior standard deviations are model estimates, not bounds on CFD mesh error. These data learn the 400x64 numerical response; only selected earlier middle-budget cases have 600x96 checks. The new confirmation uses the same mesh and does not replace a mesh convergence study.','',
        'Artifacts: `surrogate_status.json`, `heldout_predictions.csv`, `heldout_validation.png`, frozen prediction JSON files, `frozen_prediction_checksums.json`, and `independent_confirmation.json`.']
(OUT/'surrogate_report.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(status,indent=2))
