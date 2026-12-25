import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Zap,
} from "lucide-react";
import { createCompare, stepCompare } from "../api";
import type {
  CompareSnapshot,
  MetaResponse,
  PolicyName,
  RlPolicyName,
  ScenarioParams,
} from "../types";
import { LiveCharts } from "./LiveCharts";

const COMPARE_POLICIES: PolicyName[] = [
  "aodai",
  "d3qn",
  "dqn",
  "sl",
  "st",
  "random",
];

const POLICY_LABELS: Record<PolicyName, string> = {
  aodai: "AODAI",
  d3qn: "D3QN",
  dqn: "DQN",
  sl: "SL (Trễ nhỏ nhất)",
  st: "ST (Tol. nhỏ nhất)",
  random: "Random",
  manual: "Thủ công",
};

const RL_SET = new Set<string>(["aodai", "d3qn", "dqn"]);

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
  if (tier === "bs") return "#b00c1c";
  if (tier === "cloud") return "#6366f1";
  return VEHICLE_PALETTE[(action - 1) % VEHICLE_PALETTE.length];
}

interface Props {
  meta: MetaResponse | null;
  scenario: ScenarioParams;
  scenarioKey: string;
}

export const CompareView: React.FC<Props> = ({ meta, scenario, scenarioKey }) => {
  const [leftPolicy, setLeftPolicy] = useState<PolicyName>("aodai");
  const [leftSeed, setLeftSeed] = useState<number | null>(null);
  const [rightPolicy, setRightPolicy] = useState<PolicyName>("sl");
  const [rightSeed, setRightSeed] = useState<number | null>(null);

  const [compare, setCompare] = useState<CompareSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(200);

  const playingRef = useRef(false);
  playingRef.current = playing;
  const inFlightRef = useRef(false);
  const epochRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const compareRef = useRef<CompareSnapshot | null>(null);
  compareRef.current = compare;

  const stopPlay = useCallback(() => {
    setPlaying(false);
    playingRef.current = false;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const initCompare = useCallback(
    async (opts?: {
      lp?: PolicyName;
      ls?: number | null;
      rp?: PolicyName;
      rs?: number | null;
    }) => {
      stopPlay();
      const myEpoch = ++epochRef.current;
      inFlightRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const snap = await createCompare({
          ...scenario,
          left_policy: opts?.lp ?? leftPolicy,
          left_model_seed: opts?.ls !== undefined ? opts.ls : leftSeed,
          right_policy: opts?.rp ?? rightPolicy,
          right_model_seed: opts?.rs !== undefined ? opts.rs : rightSeed,
        });
        if (epochRef.current !== myEpoch) return;
        setCompare(snap);
      } catch (err) {
        if (epochRef.current !== myEpoch) return;
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (epochRef.current === myEpoch) {
          inFlightRef.current = false;
          setBusy(false);
        }
      }
    },
    [scenario, leftPolicy, leftSeed, rightPolicy, rightSeed, stopPlay]
  );

  // Re-initialize whenever shared scenario changes
  useEffect(() => {
    void initCompare();
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenarioKey]);

  const doStep = useCallback(
    async (opts: { count?: number; run_all?: boolean } = {}) => {
      const cur = compareRef.current;
      if (!cur || (cur.left.done && cur.right.done) || inFlightRef.current) {
        if (cur?.left.done && cur?.right.done) stopPlay();
        return null;
      }
      const myEpoch = epochRef.current;
      inFlightRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const next = await stepCompare(cur.compare_id, opts);
        if (epochRef.current !== myEpoch) return null;
        setCompare(next);
        if (next.left.done && next.right.done) stopPlay();
        return next;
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

  // Race-free sequential auto-play loop
  useEffect(() => {
    if (!playing) {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      return;
    }
    let cancelled = false;
    const tick = async () => {
      if (cancelled || !playingRef.current) return;
      const next = await doStep({ count: 1 });
      if (cancelled || !playingRef.current || !next || (next.left.done && next.right.done)) {
        return;
      }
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
  }, [playing, speedMs, doStep]);

  const leftCkpts = RL_SET.has(leftPolicy)
    ? meta?.checkpoints[leftPolicy as RlPolicyName] ?? []
    : [];
  const rightCkpts = RL_SET.has(rightPolicy)
    ? meta?.checkpoints[rightPolicy as RlPolicyName] ?? []
    : [];

  const done = Boolean(compare && compare.left.done && compare.right.done);
  const progressPct = compare
    ? Math.min(100, (compare.left.step_index / Math.max(1, compare.left.total_tasks)) * 100)
    : 0;

  const leftTag = compare ? compare.left.config.policy.toUpperCase() : leftPolicy.toUpperCase();
  const rightTag = compare ? compare.right.config.policy.toUpperCase() : rightPolicy.toUpperCase();

  return (
    <div className="compareShell">
      {/* Policy A vs Policy B bar */}
      <section className="card compareBar">
        <div className="compareSide">
          <span className="sideBadge left">A</span>
          <select
            value={leftPolicy}
            onChange={(e) => {
              const p = e.target.value as PolicyName;
              setLeftPolicy(p);
              setLeftSeed(null);
              void initCompare({ lp: p, ls: null });
            }}
          >
            {COMPARE_POLICIES.map((p) => (
              <option key={p} value={p}>
                {POLICY_LABELS[p]}
              </option>
            ))}
          </select>
          {leftCkpts.length > 0 && (
            <select
              value={leftSeed ?? ""}
              onChange={(e) => {
                const s = e.target.value === "" ? null : Number(e.target.value);
                setLeftSeed(s);
                void initCompare({ ls: s });
              }}
              title="Chọn seed checkpoint cho A"
            >
              <option value="">Tốt nhất</option>
              {leftCkpts.map((c) => (
                <option key={c.seed} value={c.seed}>
                  seed{c.seed}
                  {c.test_mean_tolerance_ms != null ? ` (${c.test_mean_tolerance_ms.toFixed(1)}ms)` : ""}
                </option>
              ))}
            </select>
          )}
        </div>

        <span className="vsDivider">VS</span>

        <div className="compareSide">
          <span className="sideBadge right">B</span>
          <select
            value={rightPolicy}
            onChange={(e) => {
              const p = e.target.value as PolicyName;
              setRightPolicy(p);
              setRightSeed(null);
              void initCompare({ rp: p, rs: null });
            }}
          >
            {COMPARE_POLICIES.map((p) => (
              <option key={p} value={p}>
                {POLICY_LABELS[p]}
              </option>
            ))}
          </select>
          {rightCkpts.length > 0 && (
            <select
              value={rightSeed ?? ""}
              onChange={(e) => {
                const s = e.target.value === "" ? null : Number(e.target.value);
                setRightSeed(s);
                void initCompare({ rs: s });
              }}
              title="Chọn seed checkpoint cho B"
            >
              <option value="">Tốt nhất</option>
              {rightCkpts.map((c) => (
                <option key={c.seed} value={c.seed}>
                  seed{c.seed}
                  {c.test_mean_tolerance_ms != null ? ` (${c.test_mean_tolerance_ms.toFixed(1)}ms)` : ""}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="playbackGroup">
          <button
            className="btn primary"
            disabled={busy || !compare || done}
            onClick={() => void doStep({ count: 1 })}
          >
            <SkipForward size={14} /> +1
          </button>
          <button
            className="btn"
            disabled={busy || !compare || done}
            onClick={() => void doStep({ count: 10 })}
          >
            <FastForward size={14} /> +10
          </button>
          <button
            className="btn"
            disabled={busy || !compare || done}
            onClick={() => void doStep({ count: 50 })}
          >
            +50
          </button>
          <button
            className={playing ? "btn danger" : "btn accent"}
            disabled={!compare || done}
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
            {playing ? "Dừng" : "Chạy"}
          </button>
          <button
            className="btn"
            disabled={busy || !compare || done}
            onClick={() => {
              stopPlay();
              void doStep({ run_all: true });
            }}
            title="Chạy toàn bộ slot để lấy kết quả cuối"
          >
            <Zap size={14} /> Hết slot
          </button>
          <select
            className="speedSelect"
            value={speedMs}
            onChange={(e) => setSpeedMs(Number(e.target.value))}
          >
            <option value={500}>0.5s</option>
            <option value={200}>0.2s</option>
            <option value={80}>0.08s</option>
          </select>
          <button className="btn ghost" disabled={busy} onClick={() => void initCompare()}>
            <RotateCcw size={14} /> Reset
          </button>
        </div>
      </section>

      {error && <div className="banner err">{error}</div>}
      {compare?.left.model_info.warning && (
        <div className="banner warn">
          <strong>[A · {leftTag}]</strong> {compare.left.model_info.warning}
        </div>
      )}
      {compare?.right.model_info.warning && (
        <div className="banner warn">
          <strong>[B · {rightTag}]</strong> {compare.right.model_info.warning}
        </div>
      )}

      {!compare ? (
        <div className="loadingBox">Đang khởi tạo phiên so sánh...</div>
      ) : (
        <>
          {/* Progress + Head-to-head summary */}
          <section className="card">
            <div className="panelHead">
              <div className="panelTitleInline">
                <h2>
                  Đối đầu trực tiếp: {leftTag} vs {rightTag} (Slot #{compare.left.config.slot})
                </h2>
                {done && (
                  <span className="pill ok">
                    <CheckCircle2 size={11} style={{ verticalAlign: "-1px" }} /> Hoàn tất
                  </span>
                )}
              </div>
              <span className="clockPill">
                t = {compare.left.time_s.toFixed(2)}s · Đồng thuận:{" "}
                {(compare.diff.agree_rate * 100).toFixed(1)}% · A thắng {compare.diff.left_wins} / B
                thắng {compare.diff.right_wins} / Hòa {compare.diff.ties}
              </span>
            </div>

            <div className="progressWrap">
              <div className="progressBar">
                <div className="progressFill" style={{ width: `${progressPct}%` }} />
              </div>
              <span className="progressText">
                {compare.left.step_index}/{compare.left.total_tasks} ({progressPct.toFixed(0)}%)
              </span>
            </div>

            <div className="tableScroll">
              <table className="dataTable">
                <thead>
                  <tr>
                    <th>Chỉ số</th>
                    <th className="numCol">A · {leftTag}</th>
                    <th className="numCol">B · {rightTag}</th>
                    <th className="numCol">Chênh lệch (A − B)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td className="boldCell">Mean Tolerance (ms)</td>
                    <td className="numCol monoCell boldCell">
                      {compare.left.kpis.mean_tolerance_ms.toFixed(2)}
                    </td>
                    <td className="numCol monoCell boldCell">
                      {compare.right.kpis.mean_tolerance_ms.toFixed(2)}
                    </td>
                    <td className="numCol monoCell">
                      <span
                        className={
                          compare.diff.delta_mean_tol_ms < 0
                            ? "pill ok"
                            : compare.diff.delta_mean_tol_ms > 0
                            ? "pill drop"
                            : "clockPill"
                        }
                      >
                        {compare.diff.delta_mean_tol_ms > 0 ? "+" : ""}
                        {compare.diff.delta_mean_tol_ms.toFixed(2)} ms
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td className="boldCell">p95 Tolerance (ms)</td>
                    <td className="numCol monoCell">
                      {compare.left.kpis.p95_tolerance_ms.toFixed(2)}
                    </td>
                    <td className="numCol monoCell">
                      {compare.right.kpis.p95_tolerance_ms.toFixed(2)}
                    </td>
                    <td className="numCol monoCell">
                      <span
                        className={
                          compare.diff.delta_p95_tol_ms < 0
                            ? "pill ok"
                            : compare.diff.delta_p95_tol_ms > 0
                            ? "pill drop"
                            : "clockPill"
                        }
                      >
                        {compare.diff.delta_p95_tol_ms > 0 ? "+" : ""}
                        {compare.diff.delta_p95_tol_ms.toFixed(2)} ms
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td className="boldCell">Max Tolerance (ms)</td>
                    <td className="numCol monoCell">
                      {compare.left.kpis.max_tolerance_ms.toFixed(1)}
                    </td>
                    <td className="numCol monoCell">
                      {compare.right.kpis.max_tolerance_ms.toFixed(1)}
                    </td>
                    <td className="numCol monoCell">
                      {(compare.left.kpis.max_tolerance_ms - compare.right.kpis.max_tolerance_ms).toFixed(1)} ms
                    </td>
                  </tr>
                  <tr>
                    <td className="boldCell">Tỉ lệ quá hạn</td>
                    <td className="numCol monoCell">
                      {(compare.left.kpis.drop_rate * 100).toFixed(2)}%
                    </td>
                    <td className="numCol monoCell">
                      {(compare.right.kpis.drop_rate * 100).toFixed(2)}%
                    </td>
                    <td className="numCol monoCell">
                      <span
                        className={
                          compare.diff.delta_drop_rate < 0
                            ? "pill ok"
                            : compare.diff.delta_drop_rate > 0
                            ? "pill drop"
                            : "clockPill"
                        }
                      >
                        {compare.diff.delta_drop_rate > 0 ? "+" : ""}
                        {(compare.diff.delta_drop_rate * 100).toFixed(2)}%
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td className="boldCell">Mean Delay (ms)</td>
                    <td className="numCol monoCell">
                      {compare.left.kpis.mean_delay_ms.toFixed(1)}
                    </td>
                    <td className="numCol monoCell">
                      {compare.right.kpis.mean_delay_ms.toFixed(1)}
                    </td>
                    <td className="numCol monoCell">
                      {(compare.left.kpis.mean_delay_ms - compare.right.kpis.mean_delay_ms).toFixed(1)} ms
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          {/* Overlaid Live Charts */}
          <LiveCharts
            mode="compare"
            leftSeries={compare.left.series}
            rightSeries={compare.right.series}
            leftLabel={`A · ${leftTag}`}
            rightLabel={`B · ${rightTag}`}
          />

          {/* Side-by-side Offload shares + Divergence log */}
          <section className="bottomGrid">
            <div className="card">
              <div className="panelHead">
                <h2>Phân bổ tải A vs B</h2>
              </div>
              {[
                { tag: `A · ${leftTag}`, snap: compare.left },
                { tag: `B · ${rightTag}`, snap: compare.right },
              ].map(({ tag, snap }) => (
                <div key={tag} className="compareShareBlock">
                  <div className="shareHead">{tag}</div>
                  <div className="shareBar">
                    {snap.kpis.offload_shares.map((s) =>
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
                    {snap.kpis.offload_shares.map((s) => (
                      <span key={s.action} className="shareChip">
                        <i style={{ backgroundColor: shareColor(s.tier, s.action) }} />
                        {s.label} {(s.share * 100).toFixed(0)}%
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>

            <div className="card">
              <div className="panelHead">
                <h2>Các bước chọn khác đích</h2>
                <span className="clockPill">{compare.diff.recent_divergences.length}</span>
              </div>
              <div className="tableScroll logScroll">
                <table className="dataTable">
                  <thead>
                    <tr>
                      <th className="numCol">#</th>
                      <th>A ({leftTag})</th>
                      <th className="numCol">Tol A</th>
                      <th>B ({rightTag})</th>
                      <th className="numCol">Tol B</th>
                    </tr>
                  </thead>
                  <tbody>
                    {compare.diff.recent_divergences.length === 0 ? (
                      <tr>
                        <td colSpan={5} className="emptyCell">
                          Chưa có bước khác biệt nào.
                        </td>
                      </tr>
                    ) : (
                      compare.diff.recent_divergences.map((d) => (
                        <tr key={d.step}>
                          <td className="numCol monoCell">{d.step}</td>
                          <td className="boldCell">{d.left_label}</td>
                          <td className="numCol monoCell">
                            <span className={d.left_tol_ms > 0 ? "pill drop" : "pill ok"}>
                              {d.left_tol_ms.toFixed(1)}
                            </span>
                          </td>
                          <td className="boldCell">{d.right_label}</td>
                          <td className="numCol monoCell">
                            <span className={d.right_tol_ms > 0 ? "pill drop" : "pill ok"}>
                              {d.right_tol_ms.toFixed(1)}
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
};
