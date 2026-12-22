import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Cloud,
  Cpu,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  Server,
  SkipForward,
  Sliders,
} from "lucide-react";
import { createSession, fetchMeta, stepSession, updatePolicy } from "./api";
import { Topology3Tier } from "./components/Topology3Tier";
import type { MetaResponse, PolicyName, SimSnapshot } from "./types";

const POLICY_ORDER: PolicyName[] = ["aodai", "dqn", "sl", "st", "random", "manual"];

const POLICY_LABELS: Record<PolicyName, string> = {
  aodai: "AODAI",
  dqn: "DQN",
  sl: "SL",
  st: "ST",
  random: "Random",
  manual: "Thủ công",
};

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

  // Scenario controls
  const [slot, setSlot] = useState(120);
  const [policy, setPolicy] = useState<PolicyName>("aodai");
  const [seed, setSeed] = useState(42);
  const [numVehicles, setNumVehicles] = useState(5);
  const [backhaulMbps, setBackhaulMbps] = useState(9.2);
  const [includeCloud, setIncludeCloud] = useState(true);

  // Playback
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(320);
  const timerRef = useRef<number | null>(null);
  const snapshotRef = useRef<SimSnapshot | null>(null);
  snapshotRef.current = snapshot;

  const stopPlay = useCallback(() => {
    setPlaying(false);
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const startSession = useCallback(
    async (overrides?: {
      slot?: number;
      policy?: PolicyName;
      seed?: number;
      numVehicles?: number;
      backhaulMbps?: number;
      includeCloud?: boolean;
    }) => {
      stopPlay();
      setBusy(true);
      setError(null);
      try {
        const snap = await createSession({
          slot: overrides?.slot ?? slot,
          policy: overrides?.policy ?? policy,
          seed: overrides?.seed ?? seed,
          num_vehicles: overrides?.numVehicles ?? numVehicles,
          backhaul_mbps: overrides?.backhaulMbps ?? backhaulMbps,
          include_cloud: overrides?.includeCloud ?? includeCloud,
        });
        setSnapshot(snap);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setBusy(false);
        setLoading(false);
      }
    },
    [slot, policy, seed, numVehicles, backhaulMbps, includeCloud, stopPlay]
  );

  // Initial load
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const m = await fetchMeta();
        if (!active) return;
        setMeta(m);
        setSlot(m.defaults.slot);
        setPolicy(m.defaults.policy);
        setSeed(m.defaults.seed);
        setNumVehicles(m.defaults.num_vehicles);
        setBackhaulMbps(m.defaults.backhaul_mbps);
        setIncludeCloud(m.defaults.include_cloud);
        const snap = await createSession({
          slot: m.defaults.slot,
          policy: m.defaults.policy,
          seed: m.defaults.seed,
          num_vehicles: m.defaults.num_vehicles,
          backhaul_mbps: m.defaults.backhaul_mbps,
          include_cloud: m.defaults.include_cloud,
        });
        if (!active) return;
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
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
  }, []);

  const handlePolicyChange = async (nextPolicy: PolicyName) => {
    setPolicy(nextPolicy);
    stopPlay();
    if (!snapshot) return;
    setBusy(true);
    setError(null);
    try {
      const snap = await updatePolicy(snapshot.session_id, nextPolicy);
      setSnapshot(snap);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStep = useCallback(
    async (opts: { action?: number; count?: number } = {}) => {
      const cur = snapshotRef.current;
      if (!cur || cur.done) {
        stopPlay();
        return;
      }
      if (opts.action === undefined && cur.config.policy === "manual") {
        setError("Chế độ thủ công: chọn trực tiếp một node trên sơ đồ hoặc dòng trong bảng.");
        stopPlay();
        return;
      }
      setBusy(true);
      setError(null);
      try {
        const nextSnap = await stepSession(cur.session_id, opts);
        setSnapshot(nextSnap);
        if (nextSnap.done) stopPlay();
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
        stopPlay();
      } finally {
        setBusy(false);
      }
    },
    [stopPlay]
  );

  // Auto-play interval
  useEffect(() => {
    if (!playing) {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      return;
    }
    const id = window.setInterval(() => {
      void handleStep({ count: 1 });
    }, speedMs);
    timerRef.current = id;
    return () => window.clearInterval(id);
  }, [playing, speedMs, handleStep]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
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
      } else if (/^[0-7]$/.test(e.key)) {
        const a = Number(e.key);
        if (a < cur.config.action_dim) {
          void handleStep({ action: a });
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handleStep]);

  const progressPct = snapshot
    ? Math.min(100, (snapshot.step_index / snapshot.total_tasks) * 100)
    : 0;

  const availablePolicies: PolicyName[] = meta?.policies
    ? POLICY_ORDER.filter((id) => meta.policies.some((p) => p.id === id))
    : POLICY_ORDER;

  return (
    <div className="appShell">
      {/* ==================== TOP HEADER ==================== */}
      <header className="topbar">
        <div className="brand">
          <div className="brandBadge">VECC</div>
          <h1>3-Tier Offloading Simulator</h1>
          {snapshot?.model_info.loaded && (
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
      </header>

      {/* ==================== SCENARIO CONTROL BAR ==================== */}
      <section className="controlBar" aria-label="Cấu hình kịch bản">
        <div className="controlItem">
          <label htmlFor="policySel">
            <Cpu size={12} /> Thuật toán
          </label>
          <select
            id="policySel"
            value={policy}
            onChange={(e) => void handlePolicyChange(e.target.value as PolicyName)}
          >
            {availablePolicies.map((id) => (
              <option key={id} value={id}>
                {POLICY_LABELS[id]}
              </option>
            ))}
          </select>
        </div>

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
            <button className="btn mini" onClick={() => void startSession({ slot })}>
              Nạp
            </button>
          </div>
        </div>

        <div className="controlItem">
          <label htmlFor="vehSel">
            <Server size={12} /> Xe
          </label>
          <select
            id="vehSel"
            value={numVehicles}
            onChange={(e) => {
              const v = Number(e.target.value);
              setNumVehicles(v);
              void startSession({ numVehicles: v });
            }}
          >
            {[3, 4, 5, 6, 7].map((n) => (
              <option key={n} value={n}>
                {n} xe
              </option>
            ))}
          </select>
        </div>

        <div className="controlItem">
          <div className="labelBetween">
            <label htmlFor="vcRange">
              <Sliders size={12} /> v<sub>c</sub>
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
              onMouseUp={() => void startSession({ backhaulMbps })}
              onTouchEnd={() => void startSession({ backhaulMbps })}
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
                void startSession({ includeCloud: next });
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
              void startSession({ seed: s });
            }}
          />
        </div>
      </section>

      {/* ==================== ALERTS (ONLY WHEN NEEDED) ==================== */}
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
            {/* LEFT / CENTER: 3-TIER TOPOLOGY */}
            <div className="leftPane">
              <Topology3Tier
                snapshot={snapshot}
                disabled={busy}
                onSelectAction={(a) => void handleStep({ action: a })}
              />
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
                        onClick={() => !busy && !snapshot.done && void handleStep({ action: c.action })}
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
    </div>
  );
}
