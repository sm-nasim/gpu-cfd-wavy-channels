"""Small supplementary GPR models with fixed held-out CFD splits."""
import json,csv,os,warnings
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel,Matern,WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'results/ml_surrogate';OUT.mkdir(exist_ok=True)

def model():
    kernel=ConstantKernel(1.,(1e-2,1e3))*Matern(length_scale=[1.,1.],length_scale_bounds=(.1,100),nu=2.5)+WhiteKernel(noise_level=1e-6,noise_level_bounds=(1e-8,1e-2))
    return make_pipeline(StandardScaler(),GaussianProcessRegressor(kernel=kernel,normalize_y=True,n_restarts_optimizer=3,random_state=2026))

def main():
    rows=[r for r in csv.DictReader((ROOT/'results/research_study/operating_points.csv').open()) if r['delta_L']!='']
    assert len(rows)==15
    x=np.array([[float(r['delta_L']),np.log(float(r['target_power_hat']))] for r in rows])
    results=[];predictions=[]
    # Predefined splits: no test values used for scaling or kernel fitting.
    splits={'unseen_placements':np.isin(x[:,0],[2,6]),'unseen_middle_power':np.array([r['budget']=='middle' for r in rows])}
    for target in ['theta_peak','theta_mean']:
        y=np.array([float(r[target]) for r in rows])
        for split,test in splits.items():
            train=~test;m=model();m.fit(x[train],y[train]);pred,std=m.predict(x[test],return_std=True)
            dx=np.unique(x[train,0]);pp=np.unique(x[train,1]);z=np.empty((len(dx),len(pp)))
            for i,d in enumerate(dx):
                for j,p in enumerate(pp):z[i,j]=y[train][np.flatnonzero((x[train,0]==d)&(x[train,1]==p))[0]]
            linear=RegularGridInterpolator((dx,pp),z)(x[test])
            errors=100*abs(pred/y[test]-1);baseline_errors=100*abs(linear/y[test]-1)
            results.append({'target':target,'split':split,'training_points':int(train.sum()),'test_points':int(test.sum()),
                'mean_abs_relative_error_percent':float(errors.mean()),'max_abs_relative_error_percent':float(errors.max()),
                'linear_interpolation_mean_error_percent':float(baseline_errors.mean()),
                'model_95_interval_empirical_coverage':float(np.mean(abs(pred-y[test])<=1.96*std)),
                'interval_scope':'GP posterior interval only; not a bound on CFD discretization error.'})
            for i,yp,s in zip(np.flatnonzero(test),pred,std):predictions.append({'target':target,'split':split,
                'delta_L':x[i,0],'target_power_hat':float(rows[i]['target_power_hat']),
                'CFD_value':y[i],'prediction':yp,'posterior_std':s,'source_folder':rows[i]['source_folder']})
        fitted=model();fitted.fit(x,y);joblib.dump(fitted,OUT/(target+'_gpr.joblib'))
        # Prespecified independent CFD confirmation point; no access to its outcome.
        xx=np.array([[1.,np.log(3375000.)]])
        yp,std=fitted.predict(xx,return_std=True)
        confirmation={'delta_L':1.,'power_hat':3375000.,'target':target,'prediction':float(yp[0]),'posterior_std':float(std[0]),'training_points':15}
        (OUT/(target+'_confirmation_prediction.json')).write_text(json.dumps(confirmation,indent=2)+'\n')
    with (OUT/'heldout_predictions.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
    report={'scope':'Supplementary two-input design surrogate; not the main GPU contribution.',
            'features':['delta/L','log(power_hat)'],'training_mesh':'Consistent 400x64 CFD results',
            'splits_predefined':True,'test_data_used_in_fit_or_scaling':False,'evaluation':results,
            'CFD_case_count_for_training':15,'simulation_savings_claimed':False,
            'confirmation':'Predictions frozen for delta=1, power_hat=3375000 before independent CFD confirmation.'}
    (OUT/'surrogate_status.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    for ax,target in zip(axes,['theta_peak','theta_mean']):
        for split,marker in [('unseen_placements','o'),('unseen_middle_power','s')]:
            r=[v for v in predictions if v['target']==target and v['split']==split]
            ax.scatter([v['CFD_value'] for v in r],[v['prediction'] for v in r],marker=marker,label=split)
        values=[v['CFD_value'] for v in predictions if v['target']==target];lo,hi=min(values),max(values)
        ax.plot([lo,hi],[lo,hi],'k--');ax.set_xlabel('Held-out CFD');ax.set_ylabel('GP prediction');ax.set_title(target);ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.suptitle('Supplementary ML: predictions on excluded physical operating points')
    fig.savefig(OUT/'heldout_validation.png',dpi=180);fig.savefig(OUT/'heldout_validation.pdf');plt.close(fig)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
