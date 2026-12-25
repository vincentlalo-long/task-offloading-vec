from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class SimulationConfig:
    # System topology
    include_bs: bool = True
    num_vehicles: int = 5
    include_cloud: bool = True
    tasks_per_slot: int = 800
    train_slots: int = 120
    test_slots: int = 30

    # Compute & communication
    f_local_ghz: float = 4.0
    f_vehicle_ghz: float = 2.0
    f_cloud_ghz: float = 4.0
    backhaul_mbps: float = 20.0
    bandwidth_mhz: float = 20.0
    tx_power_dbm: float = 46.0
    noise_dbm: float = -100.0
    interference_dbm: float | None = None
    path_loss_alpha: float = 4.0
    fallback_distance: float = 1.8

    # Units used by the raw data / config
    distance_unit: str = "km"       # km | m
    data_size_unit: str = "MB"      # MB for size_in, MB for size_out (15-20 KB)

    # Model semantics
    reward_mode: str = "negative_tolerance"  # negative_tolerance | tolerance
    mobility_time_mode: str = "completion"   # completion (Q_new + t) | code (Q_old + t)
    queue_semantics: str = "busy_until"      # busy_until | cpu_backlog
    normalize_state: bool = True
    carry_queues_across_slots: bool = True

    # State normalization scales (used when normalize_state is true)
    dist_norm: float = 2.5
    queue_norm: float = 5.0
    cpu_norm: float = 0.6
    size_norm: float = 2.0
    deadline_norm: float = 1.5

    # Data
    gps_dir: str = "data/gps"
    task_dir: str = "data/tasks/data800"
    gps_max_points: int = 500
    gps_horizon_s: float | None = None

    # RL hyperparameters
    seed: int = 42
    gamma: float = 0.995
    lr: float = 0.001
    batch_size: int = 32
    buffer_capacity: int = 5000
    warmup_steps: int = 10
    train_interval_dqn: int = 8
    train_interval_aodai: int = 6
    target_update_tau: float = 0.01
    hard_update_every: int | None = None
    eps_start: float = 0.1
    eps_decay: float = 0.01
    eps_decay_slots: int = 9
    eps_min: float = 0.0
    expectation_update_krate: float = 0.9999
    vehicle_capacities: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_vehicles < 0:
            raise ValueError(f"num_vehicles must be >= 0, got {self.num_vehicles}")
        if self.f_local_ghz <= 0 or self.f_vehicle_ghz <= 0 or self.f_cloud_ghz <= 0:
            raise ValueError("CPU frequencies must be strictly positive")
        if self.backhaul_mbps <= 0:
            raise ValueError(f"backhaul_mbps must be > 0, got {self.backhaul_mbps}")

        if not self.vehicle_capacities:
            self.vehicle_capacities = [float(self.f_vehicle_ghz)] * self.num_vehicles
        else:
            self.vehicle_capacities = [float(x) for x in self.vehicle_capacities]
        if len(self.vehicle_capacities) != self.num_vehicles:
            raise ValueError(
                f"vehicle_capacities has {len(self.vehicle_capacities)} entries, "
                f"expected {self.num_vehicles}"
            )
        if any(cap <= 0 for cap in self.vehicle_capacities):
            raise ValueError("All vehicle_capacities entries must be > 0")
        if self.action_dim < 1:
            raise ValueError("At least one server tier (BS, vehicles, or Cloud) must be enabled")

        valid = {
            "reward_mode": {"negative_tolerance", "tolerance"},
            "mobility_time_mode": {"completion", "code"},
            "queue_semantics": {"cpu_backlog", "busy_until"},
            "distance_unit": {"km", "m"},
            "data_size_unit": {"MB"},
        }
        for name, allowed in valid.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"{name}={value!r} not in {sorted(allowed)}")

    @property
    def num_edge_servers(self) -> int:
        return (1 if self.include_bs else 0) + self.num_vehicles

    @property
    def bs_action(self) -> int | None:
        return 0 if self.include_bs else None

    @property
    def vehicle_action_offset(self) -> int:
        return 1 if self.include_bs else 0

    def vehicle_action(self, vehicle_idx: int) -> int:
        if not (0 <= vehicle_idx < self.num_vehicles):
            raise ValueError(f"vehicle_idx={vehicle_idx} out of range [0, {self.num_vehicles})")
        return self.vehicle_action_offset + vehicle_idx

    @property
    def state_dim(self) -> int:
        return 3 + (1 if self.include_bs else 0) + 2 * self.num_vehicles

    @property
    def action_dim(self) -> int:
        return self.num_edge_servers + (1 if self.include_cloud else 0)

    @property
    def cloud_action(self) -> int | None:
        return self.num_edge_servers if self.include_cloud else None

    def describe_action(self, action: int) -> tuple[str, str, int | None]:
        """Return (label, tier, vehicle_idx) for an action index."""
        if self.include_bs and action == 0:
            return "BS (F0)", "bs", None
        v_start = self.vehicle_action_offset
        if v_start <= action < v_start + self.num_vehicles:
            v = action - v_start
            return f"F{v + 1}", "vehicle", v
        if self.include_cloud and action == self.cloud_action:
            return "Cloud", "cloud", None
        raise ValueError(f"Invalid action {action} for action_dim={self.action_dim}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SimulationConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls(**raw)
