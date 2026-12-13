from pathlib import Path
from mdlm_rethink.demo_data import generate
from mdlm_rethink.data import read_cases, split_grouped
from mdlm_rethink.cli import run_experiment

def test_demo_pipeline(tmp_path):
    file=tmp_path/'cases.jsonl'
    assert generate(file,n_sequences=10,seed=5) == 10*12*12
    rows=read_cases(file)
    train,val,test=split_grouped(rows)
    assert len(train)+len(val)+len(test)==len(rows)
    assert set(x['sequence_id'] for x in train).isdisjoint(x['sequence_id'] for x in test)
    r=run_experiment(file,tmp_path/'output','SYNTHETIC_DEMO')
    assert 0 <= r['policies']['learned']['reuse_fraction'] <= 1
    assert (tmp_path/'output/results.json').is_file()
    assert r['policies']['dense']['unsafe_reuses']==0
