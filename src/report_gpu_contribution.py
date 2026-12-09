"""Report the implemented GPU sparse kernels and reuse-policy ablations."""
import json,csv,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
OUT=ROOT/'results/gpu_contribution';OUT.mkdir(exist_ok=True)


def main():
    paths={'CPU mirror':'cpu','Metal CSR32':'metal','Metal guarded half':'metal_adaptive','Metal reverse order':'metal_reverse'}
    datasets={label:json.loads((ROOT/'results/gpu_sequence'/folder/'benchmark.json').read_text()) for label,folder in paths.items()}
    kernel=json.loads((ROOT/'results/gpu_sequence/kernel/kernel_benchmark.json').read_text())
    guard=json.loads((ROOT/'results/gpu_sequence/precision_guard/guard_check.json').read_text())
    rows=[]
    for label,s in datasets.items():
        assert s['completed'] and len(s['runs'])==12 and all(r['pass'] for r in s['runs'])
        for policy in ['always','periodic3','never','adaptive']:
            r=[v for v in s['runs'] if v['policy']==policy];times=[v['seconds'] for v in r]
            cases=[c for run in r for c in run['cases']]
            if s['backend']=='metal':assert all(c['Metal_GPU_matvec_calls']>0 for c in cases)
            rows.append({'backend':label,'policy':policy,'median_seconds':float(np.median(times)),
                'min_seconds':min(times),'max_seconds':max(times),'rebuilds':r[0]['rebuilds'],
                'max_relative_solution_error':max(c['relative_solution_error_vs_direct_CPU'] for c in cases),
                'max_original_relative_residual':max(c['original_relative_residual'] for c in cases),
                'gpu_calls_total':sum(c['Metal_GPU_matvec_calls'] or 0 for c in cases),
                'gpu_command_seconds_total':sum(c['Metal_GPU_command_seconds'] or 0 for c in cases),
                'precision_upgrades_total':sum(c.get('Metal_precision_upgrades',0) for c in cases)})
    with (OUT/'policy_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def item(backend,policy):return next(r for r in rows if r['backend']==backend and r['policy']==policy)
    base=item('Metal CSR32','always')['median_seconds'];adaptive=item('Metal CSR32','adaptive')['median_seconds']
    storage={r['precision']:r['GPU_matrix_bytes'] for r in kernel['results']}
    kernel_times={r['precision']:float(np.median([v['median_GPU_command_seconds'] for v in r['runs']])) for r in kernel['results']}
    summary={'status':'PASS numerical verification; local hybrid GPU performance measured',
        'main_contribution':'Custom persistent sparse Metal kernels, guarded coefficient compression, and a residual-based preconditioner rebuild policy on actual CFD systems.',
        'novelty_scope':'Application-specific implementation/ablation; not an invention of mixed precision or preconditioner reuse.',
        'cases_per_sequence':7,'repeats':3,'forward_policy_time_reduction_percent':100*(1-adaptive/base),
        'forward_policy_speedup_vs_always_GPU':base/adaptive,
        'CPU_adaptive_time_over_Metal_adaptive_time':item('CPU mirror','adaptive')['median_seconds']/adaptive,
        'Metal_adaptive_vs_CPU_direct_scope':'Direct CPU reference timings are retained separately; no whole-CFD GPU acceleration is established.',
        'max_solution_relative_error':max(r['max_relative_solution_error'] for r in rows),
        'max_original_system_residual':max(r['max_original_relative_residual'] for r in rows),
        'compressed_CSR_storage_reduction_percent':100*(1-storage['float16']/storage['float32']),
        'half_storage_kernel_time_reduction_percent':100*(1-kernel_times['float16']/kernel_times['float32']),
        'kernel_median_seconds':kernel_times,
        'GPU_precision_guard_manufactured_test_pass':guard['pass'],
        'scope_Metal':'GPU sparse matvec only; CPU Krylov/ILU and float64 residuals; timings include both.',
        'CUDA_Jetstream2_status':'Prepared, not run: instance SSH destination/login unavailable.',
        'timing_scope':'Per sequence includes configuration/transfers, probes, factors, corrections and verification; excludes input loading, row equilibration, reference solves and GPU server/JIT startup.',
        'CPU_CFD_background_jobs_during_final_timing':False}
    (OUT/'contribution_status.json').write_text(json.dumps(summary,indent=2)+'\n')
    with PdfPages(OUT/'gpu_research_contribution.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
        policies=['always','periodic3','never','adaptive'];x=np.arange(4)
        for shift,label,color in [(-.25,'CPU mirror','#777'),(0,'Metal CSR32','#2679b6'),(.25,'Metal guarded half','#249878')]:
            rr=[item(label,p) for p in policies];times=[r['median_seconds'] for r in rr]
            err=np.array([[r['median_seconds']-r['min_seconds'] for r in rr],[r['max_seconds']-r['median_seconds'] for r in rr]])
            axes[0].bar(x+shift,times,.24,label=label,color=color,yerr=err,capsize=3)
        axes[0].set_xticks(x,['Rebuild each','Every 3','Never rebuild','Defect rule']);axes[0].set_ylabel('Total seven-case solve sequence seconds');axes[0].legend(fontsize=8);axes[0].grid(axis='y',alpha=.25)
        rr=[item('Metal reverse order',p) for p in policies]
        axes[1].bar(x,[r['median_seconds'] for r in rr],color='#9469b1');axes[1].set_xticks(x,['Rebuild each','Every 3','Never rebuild','Defect rule']);axes[1].set_ylabel('Reverse-order sequence seconds');axes[1].grid(axis='y',alpha=.25)
        fig.suptitle('Main GPU experiment: persistent sparse CFD solves and reuse policies\nThree timed repeats after warmup; numerical checks passed; hybrid CPU/GPU scope')
        fig.savefig(OUT/'gpu_policy_comparison.png',dpi=180,bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
        kr=kernel['results'];labels=[r['precision'] for r in kr]
        axes[0].bar(labels,[1e6*np.median([t['median_GPU_command_seconds'] for t in r['runs']]) for r in kr],color=['#2679b6','#249878'])
        axes[0].set_ylabel('GPU command microseconds per sparse matvec');axes[0].grid(axis='y',alpha=.25)
        axes[1].bar(labels,[r['GPU_matrix_bytes']/1048576 for r in kr],color=['#2679b6','#249878'])
        axes[1].set_ylabel('Resident CSR matrix MiB, excluding vectors/CPU ILU');axes[1].grid(axis='y',alpha=.25)
        fig.suptitle(f"Custom Metal kernels on actual CFD matrix: {kernel['n']:,} unknowns, {kernel['nnz']:,} entries\nHalf values with float32 accumulation; quantized matvec error corrected by float64 outer verification")
        fig.savefig(OUT/'gpu_kernel_memory.png',dpi=180,bbox_inches='tight');pdf.savefig(fig);plt.close(fig)
        fig=plt.figure(figsize=(11.7,8.3));ax=fig.add_axes([.07,.07,.86,.86]);ax.axis('off')
        ax.text(0,1,'GPU-computing contribution and claim limits',fontsize=20,weight='bold',va='top')
        text=(f"Measured local forward-sequence reduction vs rebuilding each GPU case: {summary['forward_policy_time_reduction_percent']:.1f}%\n"
              f"Maximum relative solution error vs independent CPU direct solve: {summary['max_solution_relative_error']:.2e}\n"
              f"Maximum original-system relative residual: {summary['max_original_system_residual']:.2e}\n"
              f"Resident sparse-matrix storage reduction with half values: {summary['compressed_CSR_storage_reduction_percent']:.1f}%\n\n"
              f"Half-storage matvec kernel time reduction: {summary['half_storage_kernel_time_reduction_percent']:.1f}%\n\n"
              'Implemented: custom GPU CSR kernels, persistent matrix/vector storage,\n'
              'coefficient-value compression, precision upgrade, and preconditioner defect probe.\n'
              'Compare always rebuild, periodic rebuild, never rebuild, and the defect rule.\n\n'
              'Metal split: GPU sparse matvec; CPU Krylov, ILU and float64 verification.\n'
              'CuPy CUDA path: GPU sparse Krylov/factor application, CPU ILU setup.\n'
              'Jetstream2 execution is pending the instance SSH address and login.\n\n'
              'A speedup over a naive GPU workflow does not establish hardware acceleration\n'
              'over the CPU direct solver or a whole-simulation speedup.\n'
              'The reverse ordering exposes dependence on traversal order.\n\n'
              'Novelty is a modest implementation and controlled performance study.\n'
              'Reuse and mixed precision are established techniques; no global first is claimed.\n'
              'Prior GPU factor updating: Anzt et al., DOI 10.1007/s11075-016-0110-2.\n\n'
              'CFD agreement with the reference remains conditional on the adopted inlet.')
        ax.text(0,.91,text,fontsize=12,va='top',linespacing=1.5);pdf.savefig(fig);plt.close(fig)
    lines=['# GPU-computing contribution: implemented local experiment','',
        'The primary contribution is now the GPU workflow and its ablation, with CFD supplying the related linear systems. ML is supplementary.','',
        f"The residual-based rule reduces forward Metal sequence time by {summary['forward_policy_time_reduction_percent']:.2f}% versus rebuilding every case ({base:.4f}s to {adaptive:.4f}s median). This is a policy improvement within a hybrid GPU workflow, not a whole-CFD or hardware-only speedup.",'',
        f"All reported variants pass the original-system and independent CPU solution checks. Maximum relative solution error is {summary['max_solution_relative_error']:.3e}; maximum residual is {summary['max_original_system_residual']:.3e}. Half storage reduces total CSR matrix bytes by {summary['compressed_CSR_storage_reduction_percent']:.2f}%, while only the coefficient payload is halved. Indices remain full-width.",'',
        f"The custom half-storage GPU matvec reduces kernel command time by {summary['half_storage_kernel_time_reduction_percent']:.2f}% versus the float32-storage kernel on this matrix. It increases full-sequence solve time because correction work grows; kernel improvement is not a whole-solver speedup.",'',
        'The forward sequence contains actual thermal matrices at Re=100,105,110,160,165,250,120 on a common 200x32 CFD mesh. The reverse experiment changes the ordering of the same matrices; it is not a new independent matrix dataset. A manufactured cancellation example separately verifies the half-to-float32 precision upgrade.','',
        'Measured variants:','',
        '| Backend | Policy | Median seconds | Rebuilds |','|---|---|---:|---:|']
    for r in rows:lines.append(f"| {r['backend']} | {r['policy']} | {r['median_seconds']:.4f} | {r['rebuilds']} |")
    lines+=['','The local backend executes CSR matvecs on GPU. ILU factor construction/application, Krylov control and float64 residuals remain on CPU. GPU command timestamps and positive matvec counts are retained. The CUDA backend is prepared but not remotely tested; fill-factor-8 CuPy ILU setup uses CPU, while its factor solves use GPU. No backend silently substitutes a CPU direct solve.','',
        'Policy timing includes operator configuration/transfers, defect probes, preconditioner setup, correction work and numerical verification. It excludes matrix loading, independent direct reference solutions and GPU server/JIT startup. Startup costs are not a claimed whole-simulation speedup. Three policy-order-rotated repetitions follow a warmup, after the background CFD calculations complete.','',
        'Reuse and mixed precision already have prior literature. The defensible contribution is the custom implementation and workload-specific study, including negative precision/performance tradeoffs. See [Anzt et al.](https://faculty.cc.gatech.edu/~echow/pubs/anzt-chow-saak-dongarra.pdf) and [CuPy ILU execution split](https://docs.cupy.dev/en/stable/reference/generated/cupyx.scipy.sparse.linalg.spilu.html).','',
        'Jetstream2 was selected, but the instance SSH destination/login is missing. No CUDA/HPC result is reported. Files in `hpc/` and the portable bundle prepare that step.']
    (OUT/'gpu_contribution_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
