"""Non-GPU checks before launching the uploaded MDLM fork.

Usage: python scripts/preflight_summer.py
"""
from pathlib import Path
import json
import importlib.util

root=Path(__file__).resolve().parents[1]
src=root/'external/summer-mdlm'
required=['main.py','diffusion.py','models/dit.py','scripts/phase2b_sensitivity.py','scripts/phase3b_kv_reuse.py','scripts/phase4a_selective_refresh.py','scripts/phase5_budgeted_refresh.py','scripts/run_phase5_budgeted.py','experiments/phase5_budgeted/policies/sensitivity_b50.json']
errors=[]
print('Source preflight:')
for item in required:
    ok=(src/item).is_file();print('  ', 'OK  ' if ok else 'MISSING',item)
    if not ok:errors.append(item)
checkpoint=src/'checkpoints/mdlm-owt/model.safetensors'
if checkpoint.exists():
    magic=checkpoint.read_bytes()[:90]
    if b'git-lfs.github.com/spec' in magic:
        print('Checkpoint: GIT LFS POINTER, not actual weights')
        errors.append('model.safetensors is only a pointer')
    else:
        size=checkpoint.stat().st_size
        print('Checkpoint file bytes:',size)
        if size<100_000_000:errors.append('model.safetensors appears too small')
else:
    print('Checkpoint: ABSENT (expected; not bundled)')
    errors.append('download real 679 MB checkpoint from the model provider')
print('PyTorch installed:',importlib.util.find_spec('torch') is not None)
print('flash-attn installed:',importlib.util.find_spec('flash_attn') is not None)
print('Missing prerequisites:',errors)
# This is informational: exiting successfully supports routine source verification.
