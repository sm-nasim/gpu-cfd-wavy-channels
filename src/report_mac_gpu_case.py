"""Verify the actual Mac Metal thermal run against the same-mesh CPU solve."""
import json,os,time,platform
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'.cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from build_paper_validation_report import p2_field
OUT=ROOT/'results/mac_gpu_case';OUT.mkdir(exist_ok=True)


def main():
    cpu=ROOT/'runs/mac_gpu_I_re5_100x16_P2_cpu';gpu=ROOT/'runs/mac_gpu_I_re5_100x16_P2_metal'
    c=json.loads((cpu/'summary.json').read_text());g=json.loads((gpu/'summary.json').read_text())
    metrics=json.loads((gpu/'metal_thermal/metal_metrics.json').read_text())
    ca,ct=p2_field(cpu);ga,gt=p2_field(gpu)
    delta=ga['temperature_coefficients']-ca['temperature_coefficients']
    rel=float(np.linalg.norm(delta)/np.linalg.norm(ca['temperature_coefficients']))
    nu_error=100*abs(g['Nu_projected_reaction']/c['Nu_projected_reaction']-1)
    n=metrics['n'];dense=np.fromfile(gpu/'metal_thermal/matrix.f64',dtype='<f8').reshape(n,n)
    a=csr_matrix(dense);del dense
    b=np.fromfile(gpu/'metal_thermal/rhs.f64',dtype='<f8')
    times=[]
    for i in range(4):
        t0=time.perf_counter();x=spsolve(a,b);elapsed=time.perf_counter()-t0
        if i:times.append(elapsed)
    ref=np.fromfile(gpu/'metal_thermal/solution.f64',dtype='<f8')
    reduced_rel=float(np.linalg.norm(x-ref)/np.linalg.norm(x))
    gpu_times=[r['solve_with_refinement_seconds'] for r in metrics['timings']]
    cpu_median=float(np.median(times));gpu_median=float(np.median(gpu_times))
    assert metrics['GPU_factor_and_triangular_solves'] and metrics['device']=='Apple M5'
    assert rel<1e-7 and reduced_rel<1e-7 and nu_error<1e-5
    assert g['energy_imbalance_relative']<1e-8 and g['mass_imbalance_relative']<1e-8
    assert all(r['gpu_command_seconds']>0 for r in metrics['timings'])
    report={'status':'PASS: same-mesh CPU/Metal thermal equivalence',
        'device':metrics['device'],'macOS':platform.mac_ver()[0],
        'case':'I','Re':5,'Pr':6.93,'alpha':.4,'nx':100,'ny':16,
        'inlet':'Adopted developed parabolic profile','heated_wall':'Paper-style isothermal',
        'scope':'Hybrid CFD run: thermal factorization and correction solves on GPU; flow, assembly and float64 residuals on CPU. Not full-GPU CFD.',
        'GPU_algorithm':'MPS dense float32 LU, CPU float64 residuals/accumulation, GPU iterative correction solves',
        'CPU_algorithm':'SciPy float64 sparse direct LU',
        'Nu_CPU':c['Nu_projected_reaction'],'Nu_Metal':g['Nu_projected_reaction'],'Nu_difference_percent':nu_error,
        'temperature_coefficients_relative_L2':rel,'temperature_coefficients_max_abs_difference':float(abs(delta).max()),
        'reduced_solution_relative_L2':reduced_rel,'original_system_relative_residual':metrics['original_system_relative_residual'],
        'mass_imbalance_relative':g['mass_imbalance_relative'],'energy_imbalance_relative':g['energy_imbalance_relative'],
        'raw_temperature_bounds':[g['theta_min'],g['theta_max']],
        'CPU_sparse_solve_seconds':times,'GPU_mixed_solve_seconds':gpu_times,
        'CPU_sparse_solve_median_seconds':cpu_median,'GPU_mixed_solve_median_seconds':gpu_median,
        'CPU_time_over_GPU_time':cpu_median/gpu_median,
        'measured_acceleration':gpu_median<cpu_median,
        'timing_limit':'Different factorization algorithms, storage and arithmetic. GPU time includes refinement and synchronization, excludes dense conversion/process startup. Neither is an end-to-end CFD speedup.',
        'warmup_runs_each':1,'timed_repeats_each':3,'temperature_unknowns_free':n,
        'matrix_storage':'Dense GPU prototype; limited to 7000 thermal unknowns, not production finest-grid support.',
        'CPU_source_folder':str(cpu.relative_to(ROOT)),'GPU_source_folder':str(gpu.relative_to(ROOT)),
        'excluded_diagnostic':'Initial 50x12 Re250 CPU and GPU fields matched, but large scalar oscillations invalidate that coarse CFD field; excluded from accepted plots and results.'}
    (OUT/'gpu_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    with PdfPages(OUT/'mac_gpu_case_comparison.pdf') as pdf:
        fig,axes=plt.subplots(3,1,figsize=(12,8),constrained_layout=True)
        for ax,a,tr,label in [(axes[0],ca,ct,'CPU sparse thermal solve'),(axes[1],ga,gt,'Metal GPU thermal solve')]:
            ax.set_rasterization_zorder(1)
            plot=ax.tricontourf(tr,a['temperature_coefficients'],levels=np.linspace(0,1,31),cmap='inferno',extend='both',zorder=0)
            ax.set_title(label);ax.set_xlim(0,25);ax.set_ylim(-1.45,1.45);ax.set_ylabel('y/L')
        fig.colorbar(plot,ax=axes[:2].tolist(),label='theta=(T-Tin)/(Tw-Tin)',shrink=.75)
        axes[2].set_rasterization_zorder(1)
        vmax=max(float(abs(delta).max()),1e-15)
        err=axes[2].tricontourf(gt,delta,levels=np.linspace(-vmax,vmax,25),cmap='coolwarm',zorder=0)
        fig.colorbar(err,ax=axes[2],label='Metal minus CPU theta',shrink=.75)
        axes[2].set_title(f'Field difference: relative coefficient L2={rel:.2e}');axes[2].set_xlim(0,25);axes[2].set_ylim(-1.45,1.45);axes[2].set_xlabel('x/L');axes[2].set_ylabel('y/L')
        fig.suptitle('MacBook Apple M5: actual GPU thermal solve\nCase I, Re=5, alpha=0.4, Pr=6.93; adopted developed inlet; hybrid CPU/GPU\nRaw theta bounds '+f"[{g['theta_min']:.5f}, {g['theta_max']:.5f}]; same coarse mesh for backend comparison")
        fig.savefig(OUT/'cpu_gpu_temperature_comparison.png',dpi=190,bbox_inches='tight');pdf.savefig(fig,dpi=190);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
        axes[0].bar(['CPU sparse LU','Metal dense LU\n+ CPU refinement'],[cpu_median,gpu_median],color=['#555','#258d87'])
        axes[0].set_ylabel('Median thermal linear solve seconds');axes[0].grid(axis='y',alpha=.25)
        axes[1].axis('off')
        text=(f"GPU: {metrics['device']}\nFree thermal unknowns: {n}\nWarmup: 1; timed repeats: 3\n\n"
              f"Nu CPU: {c['Nu_projected_reaction']:.10f}\nNu Metal: {g['Nu_projected_reaction']:.10f}\nNu difference: {nu_error:.2e}%\n"
              f"Temperature relative L2: {rel:.2e}\nOriginal-system residual: {metrics['original_system_relative_residual']:.2e}\n\n"
              'Thermal factorization/correction solves run on GPU.\nFlow, assembly and float64 residuals run on CPU.\n'
              'Algorithms and precision differ; these timings\nare not a controlled whole-CFD GPU speedup.\n'
              'Dense Metal path is limited to small systems.\nThe finest paper-validation grids remain CPU-only.')
        axes[1].text(0,.95,text,va='top',fontsize=12,linespacing=1.5)
        fig.suptitle('GPU execution and numerical equivalence established\n'+('This prototype is faster for this solve.' if gpu_median<cpu_median else 'This dense GPU prototype is slower than the existing sparse CPU solve.'))
        fig.savefig(OUT/'thermal_solve_timing.png',dpi=190,bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
    lines=['# MacBook GPU case','',
        '**An actual Apple M5 Metal thermal solve completed and passed a same-mesh CPU comparison.** This is a hybrid CFD execution, not a full-GPU Navier–Stokes solver.','',
        'Case I: Re=5, alpha=0.4, Pr=6.93, developed parabolic inlet, 100x16 mesh, quadratic temperature. This small-mesh case tests backend equivalence; it does not replace the finest reference-validation meshes.','',
        f"Nu CPU={c['Nu_projected_reaction']:.10f}; Nu GPU={g['Nu_projected_reaction']:.10f}; relative difference={nu_error:.3e}%. Temperature coefficient relative L2={rel:.3e}; maximum absolute difference={abs(delta).max():.3e}.",'',
        f"Raw theta bounds: [{g['theta_min']:.6f}, {g['theta_max']:.6f}]. Mass imbalance={g['mass_imbalance_relative']:.3e}; heat imbalance={g['energy_imbalance_relative']:.3e}. Fields are not clipped.",'',
        '## Execution and timing','',
        'Apple Metal Performance Shaders performs float32 dense LU factorization and triangular solves. Float64 CPU residuals drive GPU correction solves until the original float64 system residual passes. Flow, mesh/matrix assembly and postprocessing stay on CPU. No CPU-solver fallback is allowed in the Metal backend.','',
        f"Median of three timed solves after one warmup: CPU sparse LU {cpu_median:.6f}s; Metal mixed solve {gpu_median:.6f}s. CPU/GPU time ratio={cpu_median/gpu_median:.3f}. Measured acceleration: {gpu_median<cpu_median}.",'',
        'This compares the existing sparse CPU algorithm with a dense GPU proof of concept. GPU timing includes synchronization and float64 residual/refinement but excludes dense conversion, input loading and process startup. It is not an end-to-end CFD speedup claim. Sparse storage and a GPU-suitable iterative/preconditioned method are required before production-scale performance claims.','',
        'The initial 50x12 Re250 experiment reproduced its CPU field but had unacceptable coarse-grid temperature oscillations on both backends. That field was excluded from the accepted GPU result and plots.','',
        '## Reproduce','',
        'Build: `xcrun swiftc -O -module-cache-path .cache/swift src/metal/thermal_lu.swift -o tools/metal_thermal_lu`.','',
        'Run `src/fem_reference_solver.py` with the same case parameters and `--thermal-backend metal`. Full commands are recorded in `docs/mac_gpu_execution.md`. Metal needs access to the host GPU; the restricted sandbox cannot enumerate it. No CUDA is used.','',
        'Official APIs: [MPS LU factorization](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixdecompositionlu), [MPS LU solve](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixsolvelu).','',
        'Artifacts: `mac_gpu_case_comparison.pdf`, `cpu_gpu_temperature_comparison.png`, `thermal_solve_timing.png`, `gpu_comparison.json`. Input matrices, GPU timing records and numerical fields remain in the raw run folders.']
    (OUT/'gpu_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
