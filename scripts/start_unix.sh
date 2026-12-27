#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m streamlit run app.py "$@"
