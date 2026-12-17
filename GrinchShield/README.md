# Grinch Shield · Will of D
HackNorth Problem 1.1. Run `START_GRINCH_SHIELD.bat` on Windows (Python 3.10+), or `python -m pip install -r requirements.txt` then `python -m uvicorn app:app --port 8000`. Open http://127.0.0.1:8000. API docs at /docs. If serialized model versions differ, run `python engine.py` to retrain.

## Real benchmark
The build environment could not resolve the UCI host. The bundled models and results are **synthetic demonstration only**, not UCI results. Run `python engine.py --download` on a connected machine to acquire and retrain using UCI (CC BY 4.0, https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Alternatively download/extract the official `SMSSpamCollection` file into `data/` and run `python engine.py`. Restart the server. The dataset manager validates imported CSV/TSV files but does not automatically use them for training. IEEE DOI 10.21227/dcym-pd69 is awaiting licensed import. Synthetic examples are generated for demonstration. 

## Demo
Open Overview, scan a fictional message, compare three model scores and feature contributions, open Grinch Lab, download CSV log, try clustering and dataset import. No live SMS collection or transmission. Model scores are not calibrated. 

## Limitations / decisions
Vanilla JS/CSS instead of React/Vite/TypeScript to remove build dependencies. Four bounded defensive perturbations (case, whitespace, Unicode normalization, punctuation proxy; not full semantic paraphrasing). Case and normalization may be no-ops. Fixed seed grouped normalized duplicates; not full semantic near-duplicate detection. Validation partition reserved but no tuning performed; fixed thresholds. Synthetic multilingual samples are sparse and categorization is experimental. No verified mobile installation, production hosting, PostgreSQL or full external dataset integration. Benchmark button loads saved measured results; rerun training script for new evaluation. No real-world performance claim. AI assistance: ChatGPT. Dockerfile included. 

## GitHub
From this directory, `git init`, `git add .`, `git commit -m "Build Grinch Shield"`, `git branch -M main`, `git remote add origin YOUR_REPOSITORY_URL`, `git push -u origin main`. Authenticate via GitHub CLI or Git Credential Manager. For an existing nonempty repo, clone it first and copy these files into a new branch rather than overwriting history. GitHub Pages cannot run the Python backend; use a Python/Docker host for deployment.
