# Game Player Research (Clash of Clans) — Mini Research Demo

A small, reproducible demo project for **game player research**:
- Creates a demo survey dataset if `survey_results.csv` is missing
- Produces basic charts (frequency, motivation, churn drivers)
- Computes a simple churn-risk proxy (demo only)
- Runs a tiny KMeans segmentation on numeric signals (fun, frustration, session length)
- Writes a short recruiter-friendly report (`report.md`)

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
