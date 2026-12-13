#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../site"
python -m http.server 8000
