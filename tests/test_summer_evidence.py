"""Regression checks for facts recovered from the provided summer repository."""
from pathlib import Path
import importlib.util

HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('summer_evidence',HERE/'scripts/analyze_summer_evidence.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_recorded_metrics_provenance_and_counts():
    data=mod.summarize(HERE/'data/summer')
    assert data['phase2b']['n_probes']==384
    assert data['phase2b']['n_unique_batches']==8
    assert data['phase5']['n_runs']==15


def test_late_stage_h_drift_recomputed_from_raw_rows():
    data=mod.summarize(HERE/'data/summer')
    stage={s['stage']:s for s in data['phase2b']['stage_summaries']}
    # Previous blog transcribed this as 0.0000942 (tenfold error).
    assert abs(stage['late']['mean_h_drift']-0.0009416472554827231)<1e-10
    assert stage['early']['mean_top1_disagreement']>stage['late']['mean_top1_disagreement']


def test_last_post_block_intervention_cannot_change_other_masked_positions():
    data=mod.summarize(HERE/'data/summer')
    assert data['phase2b']['final_block']==11
    assert data['phase2b']['final_block_masked_output_unchanged']
    for row in data['phase2b']['by_layer']:
        if row['layer']==11:
            assert row['mean_output_kl']==0
            assert row['mean_top1_disagreement']==0
            assert row['mean_h_drift']>0


def test_phase5_realized_refresh_budgets_do_not_match():
    data=mod.summarize(HERE/'data/summer')
    assert -6<data['phase5']['realized_budget_gaps']['b25']['difference_percentage_points']<-4
    assert -11<data['phase5']['realized_budget_gaps']['b50']['difference_percentage_points']<-9
