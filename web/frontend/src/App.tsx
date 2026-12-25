import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Cloud,
  Columns,
  Cpu,
  FastForward,
  Map as MapIcon,
  Network,
  Pause,
  Play,
  RotateCcw,
  Server,
  SkipForward,
  Sliders,
  Zap,
} from "lucide-react";
import { createSession, fetchMeta, stepSession, updatePolicy } from "./api";
import { CompareView } from "./components/CompareView";
import { LiveCharts } from "./components/LiveCharts";
import { Topology3Tier } from "./components/Topology3Tier";
import { TrajectoryMap2D } from "./components/TrajectoryMap2D";
import type {
  MetaResponse,
  PolicyName,
  RlPolicyName,
  ScenarioParams,
  SimSnapshot,
} from "./types";

const POLICY_ORDER: PolicyName[] = [
  "aodai",
  "d3qn",
  "dqn",
  "sl",
  "st",
  "random",
  "manual",
];

const POLICY_LABELS: Record<PolicyName, string> = {
  aodai: "AODAI",
  d3qn: "D3QN",
  dqn: "DQN",
  sl: "SL",
  st: "ST",
  random: "Random",
  manual: "Thủ công",
};

const RL_SET = new Set<string>(["aodai", "d3qn", "dqn"]);
const HETERO_TEMPLATE = [1.2, 1.6, 2.0, 2.6, 3.2, 1.8, 2.4];

const TIER_COLORS: Record<string, string> = {
  bs: "#b00c1c",
  vehicle: "#0284c7",
  cloud: "#6366f1",
};

const VEHICLE_PALETTE = [
  "#0284c7",
  "#0d9488",
  "#d97706",
  "#7c3aed",
  "#16a34a",
  "#db2777",
  "#ea580c",
];

function shareColor(tier: string, action: number): string {
  if (tier === "bs") return TIER_COLORS.bs;
  if (tier === "cloud") return TIER_COLORS.cloud;
  return VEHICLE_PALETTE[(action - 1) % VEHICLE_PALETTE.length];
}

function shortCheckpointLabel(path: string | null, policy: PolicyName, seed?: number): string {
  if (seed !== undefined) return `${policy.toUpperCase()} · seed${seed}`;
  if (!path) return policy.toUpperCase();
  const parts = path.split("/");
  return parts.length >= 2 ? `${parts[parts.length - 2]}/${parts[parts.length - 1]}` : path;
}

export default function App() {
  const [meta, setMeta] = useState<MetaResponse | null>(null);
  const [snapshot, setSnapshot] = useState<SimSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // View modes
  const [appMode, setAppMode] = useState<"single" | "compare">("single");
  const [mapMode, setMapMode] = useState<"tier" | "map2d">("tier");
  const [showAdvanced, setShowAdvanced] = useState(false);

  // Scenario controls
  const [slot, setSlot] = useState(120);
  const [policy, setPolicy] = useState<PolicyName>("aodai");
  const [modelSeed, setModelSeed] = useState<number | null>(null);
  const [seed, setSeed] = useState(42);
  const [includeBs, setIncludeBs] = useState(true);
  const [numVehicles, setNumVehicles] = useState(5);
  const [includeCloud, setIncludeCloud] = useState(true);
  const [backhaulMbps, setBackhaulMbps] = useState(9.2);
  const [fLocalGhz, setFLocalGhz] = useState(4.0);
  const [fVehicleGhz, setFVehicleGhz] = useState(2.0);
  const [heteroCpu, setHeteroCpu] = useState(false);

  // Race-free sequential playback refs
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(320);
  const playingRef = useRef(false);
  playingRef.current = playing;
  const inFlightRef = useRef(false);
  const epochRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const snapshotRef = useRef<SimSnapshot | null>(null);
  snapshotRef.current = snapshot;

  const stopPlay = useCallback(() => {
    setPlaying(false);
    playingRef.current = false;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const buildScenario = useCallback(
    (overrides?: {
      slot?: number;
      seed?: number;
      includeBs?: boolean;
      numVehicles?: number;
      includeCloud?: boolean;
      backhaulMbps?: number;
      fLocalGhz?: number;
      fVehicleGhz?: number;
      heteroCpu?: boolean;
    }): ScenarioParams => {
      const nv = overrides?.numVehicles ?? numVehicles;
      const hetero = overrides?.heteroCpu ?? heteroCpu;
      const fVeh = overrides?.fVehicleGhz ?? fVehicleGhz;
      return {
        slot: overrides?.slot ?? slot,
        seed: overrides?.seed ?? seed,
        include_bs: overrides?.includeBs ?? includeBs,
        num_vehicles: nv,
        include_cloud: overrides?.includeCloud ?? includeCloud,
        backhaul_mbps: overrides?.backhaulMbps ?? backhaulMbps,
        f_local_ghz: overrides?.fLocalGhz ?? fLocalGhz,
        f_vehicle_ghz: fVeh,
        vehicle_capacities: hetero && nv > 0 ? HETERO_TEMPLATE.slice(0, nv) : null,
      };
    },
    [
      slot,
      seed,
      includeBs,
      numVehicles,
      includeCloud,
      backhaulMbps,
      fLocalGhz,
      fVehicleGhz,
      heteroCpu,
    ]
  );

  const sharedScenario = useMemo(() => buildScenario(), [buildScenario]);
  const sharedScenarioKey = JSON.stringify(sharedScenario);

  const startSession = useCallback(
    async (overrides?: {
      slot?: number;
      policy?: PolicyName;
      modelSeed?: number | null;
      seed?: number;
      includeBs?: boolean;
      numVehicles?: number;
      includeCloud?: boolean;
      backhaulMbps?: number;
      fLocalGhz?: number;
      fVehicleGhz?: number;
      heteroCpu?: boolean;
    }) => {
      const scen = buildScenario(overrides);
      if (!scen.include_bs && scen.num_vehicles === 0 && !scen.include_cloud) {
        setError("Phải bật ít nhất một tầng xử lý (BS, Xe buýt hoặc Cloud).");
        return;
      }
      stopPlay();
      const myEpoch = ++epochRef.current;
      inFlightRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const snap = await createSession({
          ...scen,
          policy: overrides?.policy ?? policy,
          model_seed: overrides?.modelSeed !== undefined ? overrides.modelSeed : modelSeed,
        });
        if (epochRef.current !== myEpoch) return;
        setSnapshot(snap);
      } catch (err) {
        if (epochRef.current !== myEpoch) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (epochRef.current === myEpoch) {
          inFlightRef.current = false;
          setBusy(false);
          setLoading(false);
        }
      }
    },
    [buildScenario, policy, modelSeed, stopPlay]
  );

  // Initial load
  useEffect(() => {
    let active = true;
    const myEpoch = ++epochRef.current;
    (async () => {
      try {
        const m = await fetchMeta();
        if (!active) return;
        setMeta(m);
        setSlot(m.defaults.slot);
        setPolicy(m.defaults.policy);
        setSeed(m.defaults.seed);
        setIncludeBs(m.defaults.include_bs);
        setNumVehicles(m.defaults.num_vehicles);
        setIncludeCloud(m.defaults.include_cloud);
        setBackhaulMbps(m.defaults.backhaul_mbps);
        setFLocalGhz(m.defaults.f_local_ghz);
        setFVehicleGhz(m.defaults.f_vehicle_ghz);
        const snap = await createSession({
          slot: m.defaults.slot,
          policy: m.defaults.policy,
          seed: m.defaults.seed,
          include_bs: m.defaults.include_bs,
          num_vehicles: m.defaults.num_vehicles,
          include_cloud: m.defaults.include_cloud,
          backhaul_mbps: m.defaults.backhaul_mbps,
          f_local_ghz: m.defaults.f_local_ghz,
          f_vehicle_ghz: m.defaults.f_vehicle_ghz,
        });
        if (!active || epochRef.current !== myEpoch) return;
        setSnapshot(snap);
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
  }, []);

  const handlePolicyChange = async (
    nextPolicy: PolicyName,
    nextModelSeed: number | null = null
  ) => {
    setPolicy(nextPolicy);
    setModelSeed(nextModelSeed);
    stopPlay();
    if (!snapshot || appMode !== "single") return;
    const myEpoch = ++epochRef.current;
    inFlightRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const snap = await updatePolicy(snapshot.session_id, nextPolicy, nextModelSeed);
      if (epochRef.current !== myEpoch) return;
      setSnapshot(snap);
    } catch (err) {
      if (epochRef.current === myEpoch) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (epochRef.current === myEpoch) {
        inFlightRef.current = false;
        setBusy(false);
      }
    }
  };

  const handleStep = useCallback(
    async (opts: { action?: number; count?: number; run_all?: boolean } = {}) => {
      const cur = snapshotRef.current;
      if (!cur || cur.done || inFlightRef.current) {
        if (cur?.done) stopPlay();
        return null;
      }
      if (opts.action === undefined && cur.config.policy === "manual") {
        setError("Chế độ thủ công: chọn trực tiếp một node trên sơ đồ hoặc dòng trong bảng.");
        stopPlay();
        return null;
      }
      const myEpoch = epochRef.current;
      inFlightRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const nextSnap = await stepSession(cur.session_id, opts);
        if (epochRef.current !== myEpoch) return null;
        setSnapshot(nextSnap);
        if (nextSnap.done) stopPlay();
        return nextSnap;
      } catch (err) {
        if (epochRef.current === myEpoch) {
          setError(err instanceof Error ? err.message : String(err));
          stopPlay();
        }
        return null;
      } finally {
        if (epochRef.current === myEpoch) {
          inFlightRef.current = false;
          setBusy(false);
        }
      }
    },
    [stopPlay]
  );

  // Race-free sequential auto-play loop (replaces blind setInterval)
  useEffect(() => {
    if (!playing || appMode !== "single") {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      return;
    }
    let cancelled = false;
    const tick = async () => {
      if (cancelled || !playingRef.current) return;
      const next = await handleStep({ count: 1 });
      if (cancelled || !playingRef.current || !next || next.done) return;
      timerRef.current = window.setTimeout(() => void tick(), speedMs);
    };
    timerRef.current = window.setTimeout(() => void tick(), 40);
    return () => {
      cancelled = true;
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [playing, speedMs, appMode, handleStep]);

  // Keyboard shortcuts (Single mode)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (appMode !== "single") return;
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "select" || tag === "textarea") return;
      const cur = snapshotRef.current;
      if (!cur) return;
      if (e.key === " ") {
        e.preventDefault();
        if (cur.config.policy === "manual") return;
        setPlaying((p) => !p);
      } else if (e.key === "Enter" || e.key === "ArrowRight") {
        e.preventDefault();
        void handleStep({ count: 1 });
      } else if (/^[0-8]$/.test(e.key)) {
        const a = Number(e.key);
        if (a < cur.config.action_dim) {
          void handleStep({ action: a });
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [appMode, handleStep]);

  const progressPct = snapshot
    ? Math.min(100, (snapshot.step_index / Math.max(1, snapshot.total_tasks)) * 100)
    : 0;

  const availablePolicies: PolicyName[] = meta?.policies
    ? POLICY_ORDER.filter((id) => meta.policies.some((p) => p.id === id))
    : POLICY_ORDER;

  const currentCkpts = RL_SET.has(policy)
    ? meta?.checkpoints[policy as RlPolicyName] ?? []
    : [];

  return (
    <div className="appShell">
      {/* ==================== TOP HEADER ==================== */}
      <header className="topbar">
        <div className="brand">
          <div className="brandBadge">VECC</div>
          <h1>3-Tier Offloading Simulator</h1>

          <div className="modeTabs" role="tablist" aria-label="Chế độ mô phỏng">
            <button
              role="tab"
              aria-selected={appMode === "single"}
              className={appMode === "single" ? "tabBtn active" : "tabBtn"}
              onClick={() => {
                setAppMode("single");
              }}
            >
              <Network size={13} /> Mô phỏng đơn
            </button>
            <button
              role="tab"
              aria-selected={appMode === "compare"}
              className={appMode === "compare" ? "tabBtn active" : "tabBtn"}
              onClick={() => {
                stopPlay();
                setAppMode("compare");
              }}
            >
              <Columns size={13} /> So sánh song song
            </button>
          </div>

          {appMode === "single" && snapshot?.model_info.loaded && (
            <span
              className="modelChip"
              title={`PyTorch checkpoint: ${snapshot.model_info.checkpoint ?? ""}`}
            >
              <i className="statusDot" />
              {shortCheckpointLabel(
                snapshot.model_info.checkpoint,
                snapshot.config.policy,
                snapshot.model_info.seed
              )}
              {snapshot.model_info.test_mean_tolerance_ms != null && (
                <span className="modelMetric">
                  {snapshot.model_info.test_mean_tolerance_ms.toFixed(1)} ms
                </span>
              )}
            </span>
          )}
        </div>

        {appMode === "single" && (
          <div className="playbackGroup">
            <button
              className="btn primary"
              disabled={busy || !snapshot || snapshot.done || policy === "manual"}
              onClick={() => void handleStep({ count: 1 })}
              title="Chạy 1 tác vụ (Enter)"
            >
              <SkipForward size={14} /> Bước
            </button>
            <button
              className="btn"
              disabled={busy || !snapshot || snapshot.done || policy === "manual"}
              onClick={() => void handleStep({ count: 10 })}
              title="Chạy 10 tác vụ"
            >
              <FastForward size={14} /> +10
            </button>
            <button
              className={playing ? "btn danger" : "btn accent"}
              disabled={!snapshot || snapshot.done || policy === "manual"}
              onClick={() => setPlaying((p) => !p)}
              title="Chạy / Dừng (Space)"
            >
              {playing ? <Pause size={14} /> : <Play size={14} />}
              {playing ? "Dừng" : "Chạy"}
            </button>
            <button
              className="btn"
              disabled={busy || !snapshot || snapshot.done || policy === "manual"}
              onClick={() => {
                stopPlay();
                void handleStep({ run_all: true });
              }}
              title="Chạy hết slot hiện tại"
            >
              <Zap size={14} /> Hết slot
            </button>
            <select
              className="speedSelect"
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
              aria-label="Tốc độ mô phỏng"
            >
              <option value={750}>0.75s</option>
              <option value={320}>0.32s</option>
              <option value={120}>0.12s</option>
            </select>
            <button
              className="btn ghost"
              disabled={busy}
              onClick={() => void startSession()}
              title="Khởi động lại slot"
            >
              <RotateCcw size={14} /> Reset
            </button>
          </div>
        )}
      </header>

      {/* ==================== SCENARIO CONTROL BAR ==================== */}
      <section className="controlBarWrap">
        <div className="controlBar" aria-label="Cấu hình kịch bản">
          {appMode === "single" && (
            <div className="controlItem">
              <label htmlFor="policySel">
                <Cpu size={12} /> Thuật toán
              </label>
              <div className="inlineInput">
                <select
                  id="policySel"
                  value={policy}
                  onChange={(e) => void handlePolicyChange(e.target.value as PolicyName, null)}
                >
                  {availablePolicies.map((id) => (
                    <option key={id} value={id}>
                      {POLICY_LABELS[id]}
                    </option>
                  ))}
                </select>
                {currentCkpts.length > 0 && (
                  <select
                    aria-label="Chọn seed checkpoint"
                    value={modelSeed ?? ""}
                    onChange={(e) => {
                      const s = e.target.value === "" ? null : Number(e.target.value);
                      void handlePolicyChange(policy, s);
                    }}
                    style={{ maxWidth: 112 }}
                  >
                    <option value="">Tốt nhất</option>
                    {currentCkpts.map((c) => (
                      <option key={c.seed} value={c.seed}>
                        s{c.seed}
                        {c.test_mean_tolerance_ms != null
                          ? ` (${c.test_mean_tolerance_ms.toFixed(0)}ms)`
                          : ""}
                      </option>
                    ))}
                  </select>
                )}
              </div>
            </div>
          )}

          <div className="controlItem">
            <label htmlFor="slotInput" title="Slot 0–199 (tập test: 120–149)">
              <Activity size={12} /> Slot
            </label>
            <div className="inlineInput">
              <input
                id="slotInput"
                type="number"
                min={0}
                max={199}
                title="0–199 (test: 120–149)"
                value={slot}
                onChange={(e) => {
                  const v = Math.max(0, Math.min(199, Number(e.target.value) || 0));
                  setSlot(v);
                }}
              />
              {appMode === "single" && (
                <button className="btn mini" onClick={() => void startSession({ slot })}>
                  Nạp
                </button>
              )}
            </div>
          </div>

          <div className="controlItem">
            <label htmlFor="vehSel">
              <Server size={12} /> Xe buýt
            </label>
            <select
              id="vehSel"
              value={numVehicles}
              onChange={(e) => {
                const v = Number(e.target.value);
                setNumVehicles(v);
                if (appMode === "single") void startSession({ numVehicles: v });
              }}
            >
              {[0, 1, 2, 3, 4, 5, 6, 7].map((n) => (
                <option key={n} value={n}>
                  {n === 0 ? "0 xe (Tắt VS)" : `${n} xe`}
                </option>
              ))}
            </select>
          </div>

          <div className="controlItem">
            <div className="labelBetween">
              <label htmlFor="vcRange">
                <Sliders size={12} />
                <span>
                  v<sub>c</sub>
                </span>
              </label>
              <span className="rangeVal">{backhaulMbps.toFixed(1)} Mbps</span>
            </div>
            <div className="rangeWrap">
              <input
                id="vcRange"
                type="range"
                min={2}
                max={30}
                step={0.2}
                value={backhaulMbps}
                onChange={(e) => setBackhaulMbps(Number(e.target.value))}
                onMouseUp={() => appMode === "single" && void startSession({ backhaulMbps })}
                onTouchEnd={() => appMode === "single" && void startSession({ backhaulMbps })}
                onKeyUp={() => appMode === "single" && void startSession({ backhaulMbps })}
              />
            </div>
          </div>

          <div className="controlItem">
            <label htmlFor="cloudToggle">
              <Cloud size={12} /> Cloud
            </label>
            <label className="switch">
              <input
                id="cloudToggle"
                type="checkbox"
                checked={includeCloud}
                onChange={(e) => {
                  const next = e.target.checked;
                  setIncludeCloud(next);
                  if (appMode === "single") void startSession({ includeCloud: next });
                }}
              />
              <span>{includeCloud ? "Bật" : "Tắt"}</span>
            </label>
          </div>

          <div className="controlItem">
            <label htmlFor="seedInput">Seed</label>
            <input
              id="seedInput"
              type="number"
              min={0}
              value={seed}
              onChange={(e) => {
                const s = Number(e.target.value) || 0;
                setSeed(s);
                if (appMode === "single") void startSession({ seed: s });
              }}
            />
          </div>

          <div className="controlItem">
            <label>&nbsp;</label>
            <button
              className="btn ghost"
              onClick={() => setShowAdvanced((s) => !s)}
              aria-expanded={showAdvanced}
            >
              Nâng cao {showAdvanced ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>
          </div>
        </div>

        {/* Collapsible Advanced Scenario Controls */}
        {showAdvanced && (
          <div className="advancedBar">
            <div className="controlItem">
              <label htmlFor="bsToggle">Trạm gốc BS (F0)</label>
              <label className="switch">
                <input
                  id="bsToggle"
                  type="checkbox"
                  checked={includeBs}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setIncludeBs(next);
                    if (appMode === "single") void startSession({ includeBs: next });
                  }}
                />
                <span>{includeBs ? "Bật" : "Tắt"}</span>
              </label>
            </div>

            <div className="controlItem">
              <label htmlFor="fLocalInput">CPU BS (GHz)</label>
              <input
                id="fLocalInput"
                type="number"
                min={0.5}
                max={20}
                step={0.5}
                value={fLocalGhz}
                onChange={(e) => {
                  const v = Math.max(0.5, Number(e.target.value) || 4.0);
                  setFLocalGhz(v);
                  if (appMode === "single") void startSession({ fLocalGhz: v });
                }}
              />
            </div>

            <div className="controlItem">
              <label htmlFor="fVehInput">CPU Xe (GHz)</label>
              <input
                id="fVehInput"
                type="number"
                min={0.5}
                max={20}
                step={0.5}
                disabled={heteroCpu}
                value={fVehicleGhz}
                onChange={(e) => {
                  const v = Math.max(0.5, Number(e.target.value) || 2.0);
                  setFVehicleGhz(v);
                  if (appMode === "single") void startSession({ fVehicleGhz: v });
                }}
              />
            </div>

            <div className="controlItem">
              <label htmlFor="heteroToggle">Xe không đồng nhất</label>
              <label className="switch" title="1.2, 1.6, 2.0, 2.6, 3.2 GHz...">
                <input
                  id="heteroToggle"
                  type="checkbox"
                  checked={heteroCpu}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setHeteroCpu(next);
                    if (appMode === "single") void startSession({ heteroCpu: next });
                  }}
                />
                <span>{heteroCpu ? "Không đồng nhất" : "Đồng nhất"}</span>
              </label>
            </div>
          </div>
        )}
      </section>

      {/* ==================== COMPARE MODE ==================== */}
      {appMode === "compare" ? (
        <CompareView meta={meta} scenario={sharedScenario} scenarioKey={sharedScenarioKey} />
      ) : (
        <>
          {/* ==================== ALERTS ==================== */}
          {snapshot?.model_info.warning && (
            <div className="banner warn">{snapshot.model_info.warning}</div>
          )}
          {error && <div className="banner err">{error}</div>}

          {/* ==================== MAIN WORKSPACE ==================== */}
          {loading || !snapshot ? (
            <div className="loadingBox">Đang khởi tạo mô phỏng...</div>
          ) : (
            <>
              <main className="mainGrid">
                {/* LEFT / CENTER: TOPOLOGY OR 2D GPS MAP */}
                <div className="leftPane">
                  <div className="topologyCard">
                    <div className="panelHead">
                      <div className="panelTitleInline">
                        <h2>{mapMode === "tier" ? "Sơ đồ 3 tầng" : "Bản đồ quỹ đạo 2D (GPS)"}</h2>
                        {snapshot.done && <span className="pill ok">Hoàn tất</span>}
                        <div className="miniTabs">
                          <button
                            className={mapMode === "tier" ? "miniTab active" : "miniTab"}
                            onClick={() => setMapMode("tier")}
                          >
                            <Network size={12} /> 3 tầng
                          </button>
                          <button
                            className={mapMode === "map2d" ? "miniTab active" : "miniTab"}
                            onClick={() => setMapMode("map2d")}
                          >
                            <MapIcon size={12} /> Quỹ đạo 2D
                          </button>
                        </div>
                      </div>
                      <div className="legendRow">
                        <span className="legendItem">
                          <i className="dot rec" /> Đề xuất ({snapshot.config.policy.toUpperCase()})
                        </span>
                        <span className="legendItem">
                          <i className="dot ok" /> Đạt
                        </span>
                        <span className="legendItem">
                          <i className="dot drop" /> Quá hạn
                        </span>
                      </div>
                    </div>

                    {mapMode === "tier" ? (
                      <Topology3Tier
                        snapshot={snapshot}
                        disabled={busy}
                        onSelectAction={(a) => void handleStep({ action: a })}
                      />
                    ) : (
                      <TrajectoryMap2D
                        snapshot={snapshot}
                        disabled={busy}
                        onSelectAction={(a) => void handleStep({ action: a })}
                      />
                    )}
                  </div>
                </div>

                {/* RIGHT: KPIs & QUEUES */}
                <aside className="rightPane">
                  <div className="card">
                    <div className="panelHead">
                      <h2>Slot #{snapshot.config.slot}</h2>
                      <span className="clockPill">t = {snapshot.time_s.toFixed(2)}s</span>
                    </div>

                    <div className="progressWrap">
                      <div className="progressBar">
                        <div className="progressFill" style={{ width: `${progressPct}%` }} />
                      </div>
                      <span className="progressText">
                        {snapshot.step_index}/{snapshot.total_tasks} ({progressPct.toFixed(0)}%)
                      </span>
                    </div>

                    <div className="kpiGrid">
                      <div className="kpiBox">
                        <span>Mean tol.</span>
                        <strong>{snapshot.kpis.mean_tolerance_ms.toFixed(1)} ms</strong>
                      </div>
                      <div className="kpiBox">
                        <span>p95 tol.</span>
                        <strong>{snapshot.kpis.p95_tolerance_ms.toFixed(1)} ms</strong>
                      </div>
                      <div className="kpiBox">
                        <span>Quá hạn</span>
                        <strong className={snapshot.kpis.drop_rate > 0 ? "valDrop" : "valOk"}>
                          {(snapshot.kpis.drop_rate * 100).toFixed(1)}%
                        </strong>
                      </div>
                      <div className="kpiBox">
                        <span>Mean delay</span>
                        <strong>{snapshot.kpis.mean_delay_ms.toFixed(1)} ms</strong>
                      </div>
                    </div>

                    <div className="shareSection">
                      <div className="shareHead">Phân bổ tải</div>
                      <div className="shareBar">
                        {snapshot.kpis.offload_shares.map((s) =>
                          s.share > 0 ? (
                            <div
                              key={s.action}
                              style={{
                                width: `${s.share * 100}%`,
                                backgroundColor: shareColor(s.tier, s.action),
                              }}
                              title={`${s.label}: ${(s.share * 100).toFixed(1)}% (${s.count})`}
                            />
                          ) : null
                        )}
                      </div>
                      <div className="shareLegend">
                        {snapshot.kpis.offload_shares.map((s) => (
                          <span key={s.action} className="shareChip">
                            <i style={{ backgroundColor: shareColor(s.tier, s.action) }} />
                            {s.label} {(s.share * 100).toFixed(0)}%
                          </span>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* QUEUE OVERVIEW */}
                  <div className="card">
                    <div className="panelHead">
                      <h2>Hàng đợi</h2>
                    </div>
                    <div className="queueList">
                      {snapshot.bs.enabled && (
                        <div className="queueRow">
                          <span className="qLabel">BS (F0)</span>
                          <div className="qTrack">
                            <div
                              className="qFill"
                              style={{
                                width: `${Math.min(100, (snapshot.bs.queue_s / 3.0) * 100)}%`,
                                backgroundColor: "#b00c1c",
                              }}
                            />
                          </div>
                          <span className="qVal">{snapshot.bs.queue_s.toFixed(2)}s</span>
                        </div>
                      )}
                      {snapshot.vehicles.map((v) => (
                        <div key={v.id} className="queueRow">
                          <span className="qLabel">{v.id}</span>
                          <div className="qTrack">
                            <div
                              className="qFill"
                              style={{
                                width: `${Math.min(100, (v.queue_s / 3.0) * 100)}%`,
                                backgroundColor: shareColor("vehicle", v.action),
                              }}
                            />
                          </div>
                          <span className="qVal">{v.queue_s.toFixed(2)}s</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </aside>
              </main>

              {/* ==================== LIVE CHARTS ==================== */}
              <LiveCharts
                mode="single"
                series={snapshot.series}
                policyLabel={snapshot.config.policy.toUpperCase()}
              />

              {/* ==================== BOTTOM: TARGET TABLE + STEP LOG ==================== */}
              <section className="bottomGrid">
                <div className="card">
                  <div className="panelHead">
                    <h2>
                      Độ trễ dự kiến <span className="unit">(ms)</span>
                    </h2>
                  </div>
                  <div className="tableScroll">
                    <table className="dataTable">
                      <thead>
                        <tr>
                          <th>Đích</th>
                          <th className="numCol">
                            D<sub>gửi</sub>
                          </th>
                          <th className="numCol">
                            D<sub>chờ</sub>
                          </th>
                          <th className="numCol">
                            D<sub>xử lý</sub>
                          </th>
                          <th className="numCol">
                            D<sub>trả</sub>
                          </th>
                          <th className="numCol">Tổng</th>
                          <th className="numCol">Q(s,a)</th>
                          <th className="numCol">Trạng thái</th>
                        </tr>
                      </thead>
                      <tbody>
                        {snapshot.candidates.map((c) => (
                          <tr
                            key={c.action}
                            className={c.recommended ? "rowClickable rowRec" : "rowClickable"}
                            onClick={() =>
                              !busy && !snapshot.done && void handleStep({ action: c.action })
                            }
                          >
                            <td className="boldCell">
                              {c.label}
                              {c.recommended && <span className="miniBadge">Đề xuất</span>}
                            </td>
                            <td className="numCol monoCell">{c.tx_in_ms.toFixed(1)}</td>
                            <td className="numCol monoCell">{c.wait_queue_ms.toFixed(1)}</td>
                            <td className="numCol monoCell">{c.exec_ms.toFixed(1)}</td>
                            <td className="numCol monoCell">{c.tx_out_ms.toFixed(1)}</td>
                            <td className="numCol boldCell monoCell">{c.total_delay_ms.toFixed(1)}</td>
                            <td className="numCol monoCell">
                              {c.q_value !== null ? c.q_value.toFixed(3) : "—"}
                            </td>
                            <td className="numCol">
                              <span className={c.dropped ? "pill drop" : "pill ok"}>
                                {c.dropped ? `+${c.tolerance_ms.toFixed(1)} ms` : "Đạt"}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="card">
                  <div className="panelHead">
                    <h2>Nhật ký</h2>
                    <span className="clockPill">{snapshot.recent_log.length}</span>
                  </div>
                  <div className="tableScroll logScroll">
                    <table className="dataTable">
                      <thead>
                        <tr>
                          <th className="numCol">#</th>
                          <th className="numCol">t (s)</th>
                          <th>Đích</th>
                          <th className="numCol">Tổng (ms)</th>
                          <th className="numCol">Hạn (ms)</th>
                          <th className="numCol">Quá hạn</th>
                        </tr>
                      </thead>
                      <tbody>
                        {snapshot.recent_log.length === 0 ? (
                          <tr>
                            <td colSpan={6} className="emptyCell">
                              Chưa có bước nào.
                            </td>
                          </tr>
                        ) : (
                          snapshot.recent_log.map((row) => (
                            <tr key={row.step}>
                              <td className="numCol monoCell">{row.step}</td>
                              <td className="numCol monoCell">{row.time_s.toFixed(2)}</td>
                              <td className="boldCell">{row.label}</td>
                              <td className="numCol monoCell">{row.total_delay_ms.toFixed(1)}</td>
                              <td className="numCol monoCell">{(row.deadline_s * 1000).toFixed(0)}</td>
                              <td className="numCol">
                                <span className={row.dropped ? "pill drop" : "pill ok"}>
                                  {row.dropped ? `+${row.tolerance_ms.toFixed(1)} ms` : "0 ms"}
                                </span>
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>
            </>
          )}
        </>
      )}
    </div>
  );
}
