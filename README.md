# Project I — Reproducing Delay-Sensitive Task Offloading in VEC (IEEE IoTJ 2023)

Project I in HUST - 2026.1

Dựng lại môi trường mô phỏng Vehicular Edge-Cloud Computing (3 tầng: BS – Vehicular Servers – Cloud) và các thuật toán tối ưu offloading theo bài báo *Reinforcement Learning for Optimizing Delay-Sensitive Task Offloading in Vehicular Edge-Cloud Computing* (Ta Huu Binh et al., IEEE IoTJ 2023).

## Trạng thái tiến độ (Kế hoạch 6 tuần)

- **Tuần 1 (Hoàn thành):** Chốt đặc tả & sai khác (`DEVIATIONS.md`), tích hợp dữ liệu GPS 51 xe bus (`data/gps/`) và task pool 200 slot (`data/tasks/data800/`), parser `.xlsx` thuần stdlib, RL primitives không dùng Gymnasium/keras-rl (`src/rl/`), mô hình kênh truyền, di chuyển, hàng đợi.
- **Tuần 2 (Hoàn thành):** Hoàn thiện `VecEnv`, unit test kiểm thử từng công thức & step, baseline tham lam (`Random`, `SL`, `ST`), `DQN` baseline (PyTorch), script kiểm tra dữ liệu và vẽ learning curve ban đầu.
- **Tuần 3 (Hoàn thành):** Sửa các lỗi mô hình (đơn vị kênh, queue, state order, terminal của DQN), thêm `Double DQN`, `Dueling DQN`, `D3QN`; hỗ trợ chạy đa seed và tổng hợp mean/std/global p95. Toàn bộ 9 unit test đạt.
- **Tuần 4 (Kế hoạch):** Ổn định họ DQN (learning rate, epsilon, target update), bổ sung `SARSA`, khảo sát độ nhạy `backhaul_mbps`, `gamma` và chuẩn hóa trạng thái.
- **Tuần 5 (Kế hoạch):** Cài đặt `AODAI`, `ACTO-n`; chạy ablation (no-cloud/no-BS/no-VS, 3–7 VS).
- **Tuần 6 (Kế hoạch):** Chạy campaign đa seed trên 120 train + 30 test slot, tổng hợp bảng/hình, hoàn thiện báo cáo và slide.

## Cấu trúc thư mục

- `configs/`: cấu hình mô phỏng (`paper_5vs.yaml`, `smoke.yaml`).
- `data/`: trace GPS xe bus (`xe1..xe51.xlsx`) và task pool (`data800/datatask0..199.csv`).
- `src/rl/`: `Discrete`, `Box`, `BaseEnv`, `ReplayBuffer`, `GreedyPolicy`, `EpsGreedyPolicy`, `EpsGreedyHardDecayPolicy` (cài đặt từ đầu).
- `src/vec/`: `config.py`, `units.py`, `xlsx_reader.py`, `mobility.py`, `channel.py`, `compute.py`, `data_loader.py`, `metrics.py`, `env.py`.
- `src/agents/`: `base.py`, `greedy.py` (`Random`, `SL`, `ST`), `dqn.py` (`DQN`, `Double DQN`, `Dueling DQN`, `D3QN`).
- `scripts/`: `inspect_data.py`, `generate_data.py`, `run_experiment.py`, `plot_curves.py`.
- `tests/`: kiểm thử dữ liệu, công thức vật lý, `VecEnv`, agents và Web API.

## Cách chạy nhanh

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix web/frontend
npm run build --prefix web/frontend

# 1. Chạy unit tests
python -m pytest -v

# 2. Kiểm tra dữ liệu GPS & task + vẽ đồ thị quỹ đạo
python scripts/inspect_data.py

# 3. Chạy thử nghiệm (smoke hoặc full 120+30 slots)
python scripts/run_experiment.py --algo sl --config configs/smoke.yaml --seed 42
python scripts/run_experiment.py --algo st --config configs/smoke.yaml --seed 42
python scripts/run_experiment.py --algo dqn --config configs/smoke.yaml --seed 42

# 4. Chạy họ DQN đa seed trên cấu hình paper
python scripts/run_experiment.py --algo dqn --seeds 42 43 44
python scripts/run_experiment.py --algo ddqn --seeds 42 43 44
python scripts/run_experiment.py --algo dueling --seeds 42 43 44
python scripts/run_experiment.py --algo d3qn --seeds 42 43 44

# 5. Vẽ learning curve & so sánh
python scripts/plot_curves.py --runs results/dqn_multi results/ddqn_multi results/dueling_multi results/d3qn_multi --out results/comparison.png
```

## Web UI mô phỏng từng bước

Sau khi cài dependencies như trên, chạy `./run_demo.sh` và mở `http://127.0.0.1:8000` để dùng giao diện React với backend FastAPI.

`demo/index.html` mô phỏng pha eval theo từng task: hiện task hiện tại, 7 đích kèm `D_b2s/D_w/D_e/D_s2b`, vị trí + tốc độ kênh của 5 xe, queue từng server và nhật ký step. Có thể giao task bằng tay hoặc chạy chính sách SL/ST/Random.

```bash
python scripts/export_demo_data.py   # xuất lại task + GPS vào demo/data.js
python scripts/verify_demo_engine.py # đối chiếu engine JS với VecEnv
# mở trực tiếp demo/index.html, hoặc: python3 -m http.server rồi vào /demo/
```

## Kết quả sơ bộ (tuần 3, chưa chốt)

Cấu hình `paper_5vs.yaml` (5 VS, 800 task/slot, `backhaul_mbps=9.2`), 3 seed (42–44) cho họ DQN:

| Thuật toán | Mean tolerance (ms) | Drop rate |
|---|---:|---:|
| D3QN | 45.1 ± 13.2 | 0.267 |
| Dueling DQN | 61.4 ± 22.8 | 0.349 |
| Double DQN | 80.2 ± 26.9 | 0.399 |
| DQN | 109.6 ± 44.7 | 0.491 |
| SL | 119.2 | 0.560 |
| ST | 133.4 | 0.602 |
| Random | 19616.9 | 0.833 |

Kết quả còn phương sai cao giữa các seed; tuần 4 sẽ tinh chỉnh learning rate/epsilon và chạy lại trước khi chốt.
