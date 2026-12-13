"""Usage: python scripts/audit_rollouts.py --input results/rollouts.jsonl --out results/audit.json"""
import argparse
import json
from mdlm_rethink.rollout_audit import audit_file

p=argparse.ArgumentParser()
p.add_argument("--input",required=True)
p.add_argument("--out",default="results/rollout_audit.json")
p.add_argument("--tolerance",type=float,default=0.02)
a=p.parse_args()
r=audit_file(a.input,a.out,a.tolerance)
print(json.dumps({"total_comparisons":len(r["comparisons"]),
                  "matched":r["n_budget_matched"],
                  "unmatched":r["n_not_budget_matched"]},indent=2))
