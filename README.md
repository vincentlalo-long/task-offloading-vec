# VEC Task Offloading

A HUST Project I simulator for delay-sensitive task offloading across a base station, vehicular servers, and the cloud. It uses bus GPS traces to compare greedy baselines and DQN-based policies. [Research paper](https://doi.org/10.1109/JIOT.2023.3292591)

## Quick start

Tested with Python 3.11 and Node.js 22.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix web/frontend
./run_demo.sh
```

Open http://127.0.0.1:8000. For the standalone demo, open `demo/index.html` in a browser.

## Checks

Run the tests after the frontend has built. The smoke experiment writes its results to `results/`.

```bash
python -m pytest -q
python scripts/run_experiment.py --algo dqn --config configs/smoke.yaml --seed 42
```
