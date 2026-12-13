"""Copy only explicitly synthetic results to the static site."""
from pathlib import Path
import shutil
p=Path(__file__).resolve().parents[1]
src=p/'results/demo/results.json'
if not src.is_file():
    raise SystemExit('Run: mdlm-rethink demo --out results/demo')
(p/'site/data').mkdir(exist_ok=True)
shutil.copyfile(src,p/'site/data/results.json')
print('Published SYNTHETIC_DEMO data; do not describe as experimental findings.')
