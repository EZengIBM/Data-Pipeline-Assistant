#!/usr/bin/env bash
# Start the Data Pipeline Assistant on macOS / Linux.
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python3}"
if [ ! -d .venv ]; then "$PY" -m venv .venv || exit 1; fi
. .venv/bin/activate
python -c "import streamlit, pandas, pydantic, duckdb, plotly" 2>/dev/null || python -m pip install -r requirements.txt || exit 1
echo "Open http://localhost:8501 (Ctrl+C to stop)"
exec python -m streamlit run app_ui.py --server.address=localhost --server.port=8501 --browser.gatherUsageStats=false
