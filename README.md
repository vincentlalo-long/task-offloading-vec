# VEC Task Offloading

A HUST Project I simulator for delay-sensitive task offloading across a base station, vehicular servers, and the cloud. It compares greedy baselines and DQN-based policies. [Research paper](https://doi.org/10.1109/JIOT.2023.3292591)

## Quick start

Tested with Python 3.11 and Node.js 22.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix web/frontend
npm run build --prefix web/frontend
python -m uvicorn web.backend.server:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The simulator uses synthetic traces and tasks when the local dataset is missing. To use your own dataset, place GPS traces in `data/gps/` and task CSVs in `data/tasks/data800/`.

To use trained DQN or AODAI policies in the web simulator, place local checkpoints under `results/<policy>_multi/seed42/q_net.pt`.

For the standalone demo, run `python scripts/export_demo_data.py` and open `demo/index.html` locally.

## Checks

Run the tests after the frontend has built. The GPS reader integration test requires `data/gps/xe1.xlsx`. The smoke experiment writes results to `results/`.

```bash
python -m pytest -q
python scripts/run_experiment.py --algo dqn --config configs/smoke.yaml --seed 42
```
