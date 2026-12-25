export type RlPolicyName = "aodai" | "d3qn" | "dqn";
export type PolicyName = "manual" | RlPolicyName | "sl" | "st" | "random";

export type TierKind = "bs" | "vehicle" | "cloud";

export interface ScenarioParams {
  slot: number;
  seed: number;
  include_bs: boolean;
  num_vehicles: number;
  include_cloud: boolean;
  backhaul_mbps: number;
  f_local_ghz: number;
  f_vehicle_ghz: number;
  vehicle_capacities?: number[] | null;
}

export interface SimConfig extends ScenarioParams {
  policy: PolicyName;
  vehicle_capacities: number[];
  f_cloud_ghz: number;
  tasks_per_slot: number;
  action_dim: number;
}

export interface ModelInfo {
  loaded: boolean;
  warning: string | null;
  checkpoint: string | null;
  seed?: number;
  test_mean_tolerance_ms?: number | null;
}

export interface TaskInfo {
  arrival_s: number;
  cpu_gc: number;
  size_in_mb: number;
  size_out_kb: number;
  deadline_s: number;
}

export interface BsNode {
  id: string;
  action: number | null;
  cpu_ghz: number;
  queue_s: number;
  enabled: boolean;
}

export interface CloudNode {
  id: string;
  action: number | null;
  cpu_ghz: number;
  backhaul_mbps: number;
  enabled: boolean;
}

export interface VehicleNode {
  index: number;
  id: string;
  action: number;
  cpu_ghz: number;
  distance_km: number;
  rate_mbps: number;
  queue_s: number;
  x: number | null;
  y: number | null;
  route_xy: [number, number][];
  trail_xy: [number, number][];
}

export interface MobilityBounds {
  has_xy: boolean;
  min_x: number;
  max_x: number;
  min_y: number;
  max_y: number;
}

export interface CandidateDelay {
  action: number;
  label: string;
  tier: TierKind;
  tx_in_ms: number;
  wait_queue_ms: number;
  exec_ms: number;
  tx_out_ms: number;
  total_delay_ms: number;
  tolerance_ms: number;
  dropped: boolean;
  q_value: number | null;
  recommended: boolean;
}

export interface StepLogEntry {
  step: number;
  time_s: number;
  cpu_gc: number;
  size_in_mb: number;
  deadline_s: number;
  action: number;
  label: string;
  tier: TierKind;
  tx_in_ms: number;
  wait_queue_ms: number;
  exec_ms: number;
  tx_out_ms: number;
  total_delay_ms: number;
  tolerance_ms: number;
  dropped: boolean;
}

export interface OffloadShare {
  action: number;
  label: string;
  tier: TierKind;
  count: number;
  share: number;
}

export interface KpiSummary {
  processed: number;
  mean_tolerance_ms: number;
  p95_tolerance_ms: number;
  max_tolerance_ms: number;
  mean_delay_ms: number;
  drop_rate: number;
  offload_shares: OffloadShare[];
}

export interface SeriesPoint {
  step: number;
  time_s: number;
  cum_mean_tol_ms: number;
  step_tol_ms: number;
  step_delay_ms: number;
  bs_queue_s: number;
  avg_veh_queue_s: number;
  max_veh_queue_s: number;
}

export interface SimSnapshot {
  session_id: string;
  config: SimConfig;
  model_info: ModelInfo;
  step_index: number;
  total_tasks: number;
  done: boolean;
  time_s: number;
  current_task: TaskInfo | null;
  bs: BsNode;
  cloud: CloudNode;
  vehicles: VehicleNode[];
  mobility_bounds: MobilityBounds;
  candidates: CandidateDelay[];
  recommended_action: number | null;
  last_step: StepLogEntry | null;
  kpis: KpiSummary;
  series: SeriesPoint[];
  recent_log: StepLogEntry[];
}

export interface DivergenceEntry {
  step: number;
  time_s: number;
  deadline_ms: number;
  left_label: string;
  left_delay_ms: number;
  left_tol_ms: number;
  right_label: string;
  right_delay_ms: number;
  right_tol_ms: number;
}

export interface CompareDiff {
  steps: number;
  agree_count: number;
  agree_rate: number;
  delta_mean_tol_ms: number;
  delta_p95_tol_ms: number;
  delta_drop_rate: number;
  left_wins: number;
  right_wins: number;
  ties: number;
  recent_divergences: DivergenceEntry[];
}

export interface CompareSnapshot {
  compare_id: string;
  left: SimSnapshot;
  right: SimSnapshot;
  diff: CompareDiff;
}

export interface CheckpointMeta {
  seed: number;
  path: string;
  test_mean_tolerance_ms: number | null;
  test_drop_rate: number | null;
}

export interface MetaResponse {
  policies: { id: PolicyName; label: string }[];
  defaults: {
    slot: number;
    policy: PolicyName;
    seed: number;
    include_bs: boolean;
    num_vehicles: number;
    include_cloud: boolean;
    backhaul_mbps: number;
    f_local_ghz: number;
    f_vehicle_ghz: number;
  };
  slot_range: { min: number; max: number; test_start: number; test_end: number };
  checkpoints: Record<RlPolicyName, CheckpointMeta[]>;
}
