# Implementation Notes & Paper Discrepancies

1. **Đơn vị kênh truyền (`src/vec/channel.py`, `src/vec/units.py`)**
   - Paper Table I ghi $P_r = 46\text{ dBm}$ và $\sigma^2 = 100\text{ dBm}$ (nhiều khả năng là lỗi in; ta dùng $-100\text{ dBm}$).
   - Công thức Shannon được đánh giá theo đơn vị SI: $P$ và $\sigma^2$ đổi dBm $\to$ W, khoảng cách km $\to$ m, băng thông MHz $\to$ Hz; kết quả trả về Mbps.
   - Các phiên bản đầu dùng trực tiếp số dBm trong công thức khiến tốc độ chỉ còn $\approx 2.5$ Mbps; bản hiện tại cho $79$–$439$ Mbps trên dải $0.1$–$2.3$ km, phù hợp vật lý.

2. **Kích thước dữ liệu (`src/vec/env.py`)**
   - CSV lưu `size_in` theo MB ($1.5$–$2.0$) và `size_out` theo MB ($0.015$–$0.02$, tương đương $15$–$20$ KB).
   - Cả hai được đổi sang Mb ($\times 8$) trước khi chia cho tốc độ Mbps.

3. **Backhaul Cloud (`configs/paper_5vs.yaml`)**
   - Paper không công bố tốc độ cáp quang $v_c$. Ta hiệu chỉnh $v_c = 9.2$ Mbps để họ DQN cho tolerance cùng bậc với paper ($\approx 45$–$110$ ms so với $44$–$48$ ms), trong khi các heuristic bị nghẽn ($\approx 120$–$133$ ms).
   - Giá trị này là tham số hiệu chỉnh, không phải số liệu lấy trực tiếp từ paper; tuần 4 sẽ khảo sát độ nhạy.

4. **Hàng đợi (`src/vec/env.py`, `src/vec/compute.py`)**
   - Mô hình dùng mốc thời gian tuyệt đối `busy_until` cho từng server: $Q(F_j)=\max(0, B(F_j)-h_i)$.
   - Khi nhận task: $B(F_0) \leftarrow h_i + Q(F_0) + D_e$ và $B(F_n) \leftarrow h_i + \max(D_{b2s}, Q(F_n)) + D_e$.
   - Cách này tương đương dạng "busy until" và tránh lỗi double-count $D_{b2s}$ khi vừa trừ trong $Q$ vừa trừ theo $\Delta h_i$. Queue được mang sang slot kế tiếp nếu `carry_queues_across_slots: true`.
   - `compute_vehicle_delay` vẫn giữ hai chế độ `cpu_backlog`/`busy_until` để kiểm thử; `VecEnv` dùng mốc tuyệt đối tương ứng `busy_until`.

5. **Reward (`src/vec/compute.py`)**
   - Paper §IV-D in $R(N_i) = \max(0, D(N_i))$ nhưng mô tả "minus tolerance time".
   - Ta dùng `reward_mode: negative_tolerance`: $R(N_i)=\min(0, d_i-D(N_i))=-\max(0,D(N_i)-d_i)$.

6. **Trạng thái (`src/vec/env.py`)**
   - Vector $(2N+4)$ chiều ($14$ với $N=5$): $[r_i, s_{in}, d_i, Q(F_0), d(F_1), Q(F_1), \dots, d(F_N), Q(F_N)]$.
   - `normalize_state: true` với các scale cố định: khoảng cách $2.5$ km, queue $5$ s, CPU $0.6$ GC, kích thước $2$ MB, deadline $1.5$ s.
   - Thứ tự này bám theo paper; code cũ dùng $[d_0,Q_0,\dots,Q_{local},r,s_{in},d]$ và không chuẩn hóa.

7. **Mobility (`src/vec/mobility.py`)**
   - Nội suy tuyến tính bằng `bisect` theo timestamp GPS; có horizon $4500$ s và fallback distance.
   - `mobility_time_mode: completion` (mặc định) truy vấn vị trí xe tại thời điểm hoàn thành task để tính kênh trả kết quả; `code` giữ hành vi cũ (truy vấn tại $Q_{old}+t$).

8. **DQN và terminal (`src/agents/dqn.py`, `scripts/run_experiment.py`)**
   - Mỗi slot là một episode $800$ task; transition cuối slot không đưa `next_state=0` vào replay buffer.
   - Hỗ trợ `double` (Double DQN), `dueling` (Dueling DQN) và `d3qn` (kết hợp cả hai); target update mềm theo `target_update_tau` hoặc cứng theo `hard_update_every`.
   - Kết quả tuần 3 còn phương sai cao giữa seed; tuần 4 sẽ tinh chỉnh learning rate/epsilon trước khi chốt.

9. **Phụ thuộc**
   - Tự cài đặt `Discrete`, `Box`, `BaseEnv`, `ReplayBuffer`, `EpsGreedyHardDecayPolicy` và parser `.xlsx`; không dùng `gymnasium`, `keras-rl`, `openpyxl`.
