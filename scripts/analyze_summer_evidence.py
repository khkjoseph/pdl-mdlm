"""Analyze the actual measured CSV files from the user's August 2026 MDLM study.

Only recorded measurements are used. No synthetic data, model, or GPU required.
The logic deliberately separates local-probe metrics from full-rollout aggregates.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean

STAGES = ("early", "mid_early", "mid_late", "late")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def summarize(root):
    root = Path(root)
    probes = read_csv(root / "phase2b_sensitivity.csv")
    phase5 = read_csv(root / "phase5_runs.csv")
    if not probes or not phase5:
        raise ValueError("Recorded Phase 2B and Phase 5 CSV files are required")
    for field in ("stage", "layer", "h_drift", "output_kl", "top1_disagreement"):
        if field not in probes[0]:
            raise ValueError(f"Phase 2B CSV missing required field {field}")
    for field in ("method", "seed", "gen_ppl", "actual_optional_refresh_fraction", "transformer_compute_reduction", "seconds_per_sequence"):
        if field not in phase5[0]:
            raise ValueError(f"Phase 5 CSV missing required field {field}")

    groups = defaultdict(list)
    for r in probes:
        groups[(r["stage"], int(r["layer"]))].append(r)
    stages=[]
    by_layer=[]
    for st in STAGES:
        current=[r for r in probes if r['stage']==st]
        if not current:
            continue
        stages.append({"stage":st,"n":len(current),"mean_h_drift":mean(float(r['h_drift']) for r in current),"mean_output_kl":mean(float(r['output_kl']) for r in current),"mean_top1_disagreement":mean(float(r['top1_disagreement']) for r in current)})
        for layer in sorted({int(r['layer']) for r in current}):
            subset=groups[(st,layer)]
            by_layer.append({"stage":st,"layer":layer,"n":len(subset),"mean_h_drift":mean(float(r['h_drift']) for r in subset),"mean_output_kl":mean(float(r['output_kl']) for r in subset),"mean_top1_disagreement":mean(float(r['top1_disagreement']) for r in subset)})
    if len(stages)!=4:
        raise ValueError('Expected all four denoising stages')
    final_layer=max(r['layer'] for r in by_layer)
    final_rows=[r for r in by_layer if r['layer']==final_layer]
    # Observational check, not an assumption that late layers are always unimportant.
    final_zero=all(abs(r['mean_output_kl'])<1e-12 and abs(r['mean_top1_disagreement'])<1e-12 for r in final_rows)

    baseline={r['seed']:float(r['gen_ppl']) for r in phase5 if r['method']=='dense'}
    pp=defaultdict(list)
    for r in phase5:
        if r['seed'] not in baseline:
            raise ValueError(f"Missing same-seed dense reference for {r['seed']}")
        gp=float(r['gen_ppl'])
        pp[r['method']].append({'seed':r['seed'], 'gen_ppl':gp,'delta_gen_ppl':gp-baseline[r['seed']], 'abs_delta_gen_ppl':abs(gp-baseline[r['seed']]),'optional_refresh_fraction':float(r['actual_optional_refresh_fraction']), 'transformer_compute_reduction':float(r['transformer_compute_reduction']), 'seconds_per_sequence':float(r['seconds_per_sequence'])})
    policies=[]
    for name,rows in sorted(pp.items()):
        policies.append({'method':name,'n_runs':len(rows),'mean_gen_ppl':mean(r['gen_ppl'] for r in rows),'mean_abs_delta_gen_ppl':mean(r['abs_delta_gen_ppl'] for r in rows),'mean_optional_refresh_fraction':mean(r['optional_refresh_fraction'] for r in rows),'mean_transformer_compute_reduction':mean(r['transformer_compute_reduction'] for r in rows),'mean_seconds_per_sequence':mean(r['seconds_per_sequence'] for r in rows)})
    pmap={r['method']:r for r in policies}
    budget_gaps={}
    for b in ('b25','b50'):
        u=pmap['uniform_'+b]; s=pmap['sensitivity_'+b]
        budget_gaps[b]={'uniform_actual_optional':u['mean_optional_refresh_fraction'],'sensitivity_actual_optional':s['mean_optional_refresh_fraction'],'difference_percentage_points':100*(s['mean_optional_refresh_fraction']-u['mean_optional_refresh_fraction'])}
    return {'provenance':'ACTUAL RECORDED SUMMER 2026 MDLM EXPERIMENTS; not a new GPU run','phase2b':{'n_probes':len(probes),'n_unique_batches':len({r['batch_idx'] for r in probes}),'stage_summaries':stages,'by_layer':by_layer,'final_block':final_layer,'final_block_masked_output_unchanged':final_zero},'phase5':{'n_runs':len(phase5),'policies':policies,'realized_budget_gaps':budget_gaps},'caveats':['Phase 2B: intervention replaces already-revealed tokens at ONE block output; KL and disagreement are measured on remaining masked positions. This is not a full rollout.','The last block has zero effect on OTHER masked positions under this post-block intervention because the remaining output head is positionwise; it does not mean that the last block can be skipped in inference.','Phase 5: generative perplexity is evaluated on independently generated samples; paired seed differences are descriptive, not a causal proof of per-sample quality retention.','Phase 5: uniform and sensitivity policies have unequal realized optional refresh fractions, despite equal nominal targets.','Summer results do not establish an actual GPU speedup for selective refresh.']}


def write_plot(data, outpath):
    import matplotlib.pyplot as plt
    stages=data['phase2b']['stage_summaries']
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.4), constrained_layout=True)
    for st in STAGES:
        r=sorted((x for x in data['phase2b']['by_layer'] if x['stage']==st),key=lambda x:x['layer'])
        axes[0].plot([x['layer']+1 for x in r],[x['mean_output_kl'] for x in r],marker='.',label=st.replace('_',' '))
    axes[0].set_title('Measured one-step output KL')
    axes[0].set_xlabel('Intervened block (1-based)')
    axes[0].set_ylabel('KL on masked target positions')
    axes[0].legend(frameon=False,fontsize=8)
    pol={p['method']:p for p in data['phase5']['policies']}
    for name in ['uniform_b25','sensitivity_b25','uniform_b50','sensitivity_b50']:
        p=pol[name]
        axes[1].scatter(100*p['mean_transformer_compute_reduction'],p['mean_abs_delta_gen_ppl'],s=65,marker='o' if name.startswith('uniform') else 's')
        axes[1].annotate(name.replace('_','-'),(100*p['mean_transformer_compute_reduction'],p['mean_abs_delta_gen_ppl']),xytext=(4,4),textcoords='offset points',fontsize=8)
    axes[1].set_xlabel('Estimated Transformer MAC reduction (%)')
    axes[1].set_ylabel('Mean |Δ generative PPL| (same-seed reference)')
    axes[1].set_title('Recorded Phase 5; budgets not matched')
    axes[1].grid(alpha=.2)
    fig.savefig(outpath,dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='data/summer')
    p.add_argument('--out',default='results/summer_verified')
    p.add_argument('--site-json',default='site/data/summer_evidence.json')
    args=p.parse_args()
    data=summarize(args.input)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    site=Path(args.site_json);site.parent.mkdir(parents=True,exist_ok=True)
    site.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    write_plot(data,out/'summer_evidence.png')
    print('Real Phase 2B probe records:',data['phase2b']['n_probes'])
    print('Phase 5 runs:',data['phase5']['n_runs'])
    for v in data['phase2b']['stage_summaries']:
        print('Stage',v['stage'],'H drift=',round(v['mean_h_drift'],9),'top1=',round(v['mean_top1_disagreement'],6))
    print('Phase 5 realized budget gaps:',data['phase5']['realized_budget_gaps'])
    print('Wrote',out,'and',site)

if __name__=='__main__':main()
