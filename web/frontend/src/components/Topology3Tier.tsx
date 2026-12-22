import React, { useMemo } from "react";
import type { CandidateDelay, SimSnapshot, VehicleNode } from "../types";

interface Props {
  snapshot: SimSnapshot;
  onSelectAction: (action: number) => void;
  disabled?: boolean;
}

interface BusLayout {
  v: VehicleNode;
  x: number;
  y: number;
  facingRight: boolean;
}

const MAX_DIST_KM = 2.5;
const CENTER_X = 460;
const UPPER_LANE_Y = 362;
const LOWER_LANE_Y = 434;

// Bus half-width is 64 (width = 128). Road inner bounds: 26..894.
const LEFT_MIN_X = 98;
const LEFT_MAX_X = 386;
const RIGHT_MIN_X = 534;
const RIGHT_MAX_X = 822;
const MIN_BUS_GAP = 138;

function queueColor(q: number): string {
  if (q < 0.45) return "#16a34a";
  if (q < 1.1) return "#d97706";
  return "#dc2626";
}

function resolveGroupOverlap(
  group: BusLayout[],
  minX: number,
  maxX: number,
  minGap: number
): void {
  if (group.length <= 1) return;
  group.sort((a, b) => a.x - b.x);
  // Clamp initial positions
  for (const item of group) {
    item.x = Math.max(minX, Math.min(maxX, item.x));
  }
  // Forward pass: push right
  for (let i = 1; i < group.length; i++) {
    if (group[i].x - group[i - 1].x < minGap) {
      group[i].x = Math.min(maxX, group[i - 1].x + minGap);
    }
  }
  // Backward pass: push left if right edge constrained
  for (let i = group.length - 2; i >= 0; i--) {
    if (group[i + 1].x - group[i].x < minGap) {
      group[i].x = Math.max(minX, group[i + 1].x - minGap);
    }
  }
}

function layoutVehicles(vehicles: VehicleNode[]): BusLayout[] {
  const raw: BusLayout[] = vehicles.map((v, idx) => {
    const clamped = Math.max(0.05, Math.min(MAX_DIST_KM, v.distance_km));
    const ratio = clamped / MAX_DIST_KM;
    const onLeft = idx % 2 === 0;
    const lane = Math.floor(idx / 2) % 2;
    const x = onLeft
      ? LEFT_MAX_X - ratio * (LEFT_MAX_X - LEFT_MIN_X)
      : RIGHT_MIN_X + ratio * (RIGHT_MAX_X - RIGHT_MIN_X);
    const y = lane === 0 ? UPPER_LANE_Y : LOWER_LANE_Y;
    return { v, x, y, facingRight: onLeft };
  });

  for (const laneY of [UPPER_LANE_Y, LOWER_LANE_Y]) {
    resolveGroupOverlap(
      raw.filter((b) => b.y === laneY && b.x < CENTER_X),
      LEFT_MIN_X,
      LEFT_MAX_X,
      MIN_BUS_GAP
    );
    resolveGroupOverlap(
      raw.filter((b) => b.y === laneY && b.x >= CENTER_X),
      RIGHT_MIN_X,
      RIGHT_MAX_X,
      MIN_BUS_GAP
    );
  }
  return raw;
}

export const Topology3Tier: React.FC<Props> = ({ snapshot, onSelectAction, disabled }) => {
  const { bs, cloud, vehicles, candidates, recommended_action, last_step, current_task, done } =
    snapshot;

  const candByAction = useMemo(() => {
    const map = new Map<number, CandidateDelay>();
    for (const c of candidates) map.set(c.action, c);
    return map;
  }, [candidates]);

  const buses = useMemo(() => layoutVehicles(vehicles), [vehicles]);

  const lastAction = last_step?.action ?? null;
  const lastDropped = last_step?.dropped ?? false;
  const animKey = last_step ? `step-${last_step.step}` : "idle";

  const cloudCand = cloud.action !== null ? candByAction.get(cloud.action) : undefined;
  const bsCand = candByAction.get(bs.action);

  const cloudIsLast = cloud.enabled && cloud.action !== null && lastAction === cloud.action;
  const cloudIsRec = cloud.enabled && cloud.action !== null && recommended_action === cloud.action;
  const bsIsLast = lastAction === bs.action;
  const bsIsRec = recommended_action === bs.action;

  const canClick = !disabled && !done;

  return (
    <div className="topologyCard">
      <div className="panelHead">
        <div className="panelTitleInline">
          <h2>Sơ đồ 3 tầng</h2>
          {done && <span className="pill ok">Hoàn tất</span>}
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

      <svg
        viewBox="0 0 920 500"
        className="topologySvg"
        role="img"
        aria-label="Sơ đồ 3 tầng Cloud, Base Station và Xe buýt"
      >
        <defs>
          <linearGradient id="skyBg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#eff6ff" />
            <stop offset="100%" stopColor="#f8fafc" />
          </linearGradient>
          <linearGradient id="bsBg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#fff7f7" />
            <stop offset="100%" stopColor="#ffffff" />
          </linearGradient>
          <linearGradient id="roadBg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#334155" />
            <stop offset="50%" stopColor="#1e293b" />
            <stop offset="100%" stopColor="#334155" />
          </linearGradient>
          <filter id="softShadow" x="-15%" y="-15%" width="130%" height="130%">
            <feDropShadow dx="0" dy="2" stdDeviation="3" floodColor="#0f172a" floodOpacity="0.08" />
          </filter>
          <marker
            id="arrowSlate"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
          </marker>
        </defs>

        {/* ===================== TIER 3: CLOUD BAND ===================== */}
        <rect x="12" y="8" width="896" height="112" rx="12" fill="url(#skyBg)" stroke="#dbeafe" />
        <text x="24" y="25" className="tierTag" fill="#1d4ed8">
          TẦNG 3 · CLOUD
        </text>

        {/* ===================== TIER 2: BASE STATION BAND ===================== */}
        <rect x="12" y="132" width="896" height="148" rx="12" fill="url(#bsBg)" stroke="#f3d5d8" />
        <text x="24" y="150" className="tierTag" fill="#b00c1c">
          TẦNG 2 · BASE STATION
        </text>

        {/* ===================== TIER 1: VEHICULAR ROAD BAND ===================== */}
        <rect x="12" y="292" width="896" height="198" rx="12" fill="#f1f5f9" stroke="#cbd5e1" />
        <text x="24" y="311" className="tierTag" fill="#334155">
          TẦNG 1 · XE BUÝT ({vehicles.length} XE)
        </text>

        {/* Asphalt road surface */}
        <rect x="26" y="324" width="868" height="148" rx="10" fill="url(#roadBg)" />
        {/* Road lane markings */}
        <line
          x1="40"
          y1="398"
          x2="880"
          y2="398"
          stroke="#fbbf24"
          strokeWidth="2.5"
          strokeDasharray="16 14"
          opacity="0.72"
        />
        {/* Center BS projection line on road */}
        <line
          x1={CENTER_X}
          y1="324"
          x2={CENTER_X}
          y2="472"
          stroke="#94a3b8"
          strokeWidth="1.2"
          strokeDasharray="4 4"
          opacity="0.55"
        />
        <text x={CENTER_X} y="485" textAnchor="middle" className="roadTick">
          0 km
        </text>
        <text x={LEFT_MIN_X} y="485" textAnchor="middle" className="roadTick">
          2.5 km
        </text>
        <text x={RIGHT_MAX_X} y="485" textAnchor="middle" className="roadTick">
          2.5 km
        </text>

        {/* ===================== LINKS: CLOUD <-> BS ===================== */}
        <g>
          <line
            x1={CENTER_X}
            y1="108"
            x2={CENTER_X}
            y2="166"
            stroke={
              !cloud.enabled
                ? "#cbd5e1"
                : cloudIsLast
                ? lastDropped
                  ? "#dc2626"
                  : "#16a34a"
                : cloudIsRec
                ? "#2563eb"
                : "#94a3b8"
            }
            strokeWidth={cloudIsLast ? 3.5 : cloudIsRec ? 2.8 : 2}
            strokeDasharray={!cloud.enabled ? "5 5" : cloudIsLast ? "8 5" : undefined}
            className={cloudIsLast ? "flowLine" : undefined}
          />
          {/* Fiber badge */}
          <rect
            x={CENTER_X + 12}
            y="124"
            width="118"
            height="20"
            rx="10"
            fill="#ffffff"
            stroke="#cbd5e1"
          />
          <text x={CENTER_X + 71} y="137.5" textAnchor="middle" className="linkBadgeText">
            {cloud.enabled ? `v_c = ${cloud.backhaul_mbps.toFixed(1)} Mbps` : "v_c: Tắt"}
          </text>

          {cloudIsLast && (
            <circle key={`${animKey}-cloud`} r="5.5" fill={lastDropped ? "#dc2626" : "#16a34a"}>
              <animateMotion
                dur="0.65s"
                repeatCount="2"
                path={`M ${CENTER_X} 166 L ${CENTER_X} 108`}
              />
            </circle>
          )}
        </g>

        {/* ===================== LINKS: BS <-> VEHICLES ===================== */}
        {buses.map(({ v, x, y }) => {
          const isLast = lastAction === v.action;
          const isRec = recommended_action === v.action;
          const startX = CENTER_X;
          const startY = 260;
          const endX = x;
          const endY = y - 26;
          const ctrlX = (startX + endX) / 2;
          const ctrlY = 294;
          const pathD = `M ${startX} ${startY} Q ${ctrlX} ${ctrlY} ${endX} ${endY}`;

          return (
            <g key={`link-${v.id}`}>
              <path
                d={pathD}
                fill="none"
                stroke={
                  isLast
                    ? lastDropped
                      ? "#dc2626"
                      : "#16a34a"
                    : isRec
                    ? "#d97706"
                    : "#94a3b8"
                }
                strokeWidth={isLast ? 3.5 : isRec ? 2.5 : 1.3}
                strokeDasharray={isLast ? "7 5" : isRec ? "5 4" : "3 4"}
                opacity={isLast || isRec ? 0.95 : 0.55}
                className={isLast ? "flowLine" : undefined}
              />
              {isLast && (
                <circle
                  key={`${animKey}-${v.id}`}
                  r="5.5"
                  fill={lastDropped ? "#dc2626" : "#16a34a"}
                >
                  <animateMotion dur="0.6s" repeatCount="2" path={pathD} />
                </circle>
              )}
            </g>
          );
        })}

        {/* ===================== NODE: CLOUD (TOP CENTER) ===================== */}
        <g
          className={canClick && cloud.enabled ? "nodeClickable" : "nodeDisabled"}
          onClick={() => {
            if (canClick && cloud.enabled && cloud.action !== null) {
              onSelectAction(cloud.action);
            }
          }}
          filter="url(#softShadow)"
        >
          <rect
            x={CENTER_X - 142}
            y="22"
            width="284"
            height="86"
            rx="14"
            fill={!cloud.enabled ? "#f1f5f9" : cloudIsLast ? (lastDropped ? "#fef2f2" : "#f0fdf4") : "#ffffff"}
            stroke={
              !cloud.enabled
                ? "#cbd5e1"
                : cloudIsLast
                ? lastDropped
                  ? "#dc2626"
                  : "#16a34a"
                : cloudIsRec
                ? "#2563eb"
                : "#93c5fd"
            }
            strokeWidth={cloudIsLast || cloudIsRec ? 2.8 : 1.6}
          />
          {/* Cloud icon */}
          <g transform={`translate(${CENTER_X - 128}, 39)`}>
            <path
              d="M12 34h32a10 10 0 0 0 2-19.8A14.5 14.5 0 0 0 17 10a11 11 0 0 0-5 24z"
              fill={!cloud.enabled ? "#cbd5e1" : "#3b82f6"}
              opacity="0.18"
              stroke={!cloud.enabled ? "#94a3b8" : "#2563eb"}
              strokeWidth="2.2"
            />
            <line
              x1="19"
              y1="24"
              x2="38"
              y2="24"
              stroke={!cloud.enabled ? "#94a3b8" : "#1d4ed8"}
              strokeWidth="2"
              strokeLinecap="round"
            />
            <line
              x1="22"
              y1="29"
              x2="35"
              y2="29"
              stroke={!cloud.enabled ? "#94a3b8" : "#1d4ed8"}
              strokeWidth="2"
              strokeLinecap="round"
            />
          </g>
          <text x={CENTER_X - 68} y="47" className="nodeTitle">
            Cloud Server
          </text>
          <text x={CENTER_X - 68} y="65" className="nodeSub">
            {cloud.enabled ? `${cloud.cpu_ghz.toFixed(1)} GHz · Q = 0` : "Đã tắt"}
          </text>
          {cloud.enabled && cloudCand && (
            <text
              x={CENTER_X - 68}
              y="86"
              className="nodeMetric"
              fill={cloudCand.dropped ? "#dc2626" : "#15803d"}
            >
              {cloudCand.total_delay_ms.toFixed(1)} ms
              {cloudCand.q_value !== null ? ` · Q=${cloudCand.q_value.toFixed(2)}` : ""}
            </text>
          )}
          {cloudIsRec && (
            <g transform={`translate(${CENTER_X + 70}, 14)`}>
              <rect width="64" height="17" rx="8.5" fill="#2563eb" />
              <text x="32" y="11.5" textAnchor="middle" className="pillWhite">
                ĐỀ XUẤT
              </text>
            </g>
          )}
        </g>

        {/* ===================== INCOMING TASK CARD (LEFT OF BS) ===================== */}
        <g filter="url(#softShadow)">
          <rect
            x="26"
            y="166"
            width="248"
            height="94"
            rx="12"
            fill="#ffffff"
            stroke="#e2e8f0"
            strokeWidth="1.5"
          />
          <text x="40" y="186" className="cardMiniTitle">
            TÁC VỤ #{Math.min(snapshot.step_index + 1, snapshot.total_tasks)} /{" "}
            {snapshot.total_tasks}
          </text>
          {current_task ? (
            <>
              <text x="40" y="206" className="monoSmall">
                CPU {current_task.cpu_gc.toFixed(3)} GC · In {current_task.size_in_mb.toFixed(2)} MB
              </text>
              <text x="40" y="224" className="monoSmall">
                Out {current_task.size_out_kb.toFixed(1)} KB · t = {current_task.arrival_s.toFixed(2)}s
              </text>
              <text x="40" y="245" className="monoBold" fill="#b00c1c">
                Hạn chót: {(current_task.deadline_s * 1000).toFixed(0)} ms
              </text>
            </>
          ) : (
            <text x="40" y="220" className="nodeSub">
              Đã xong slot. Bấm Reset để chạy lại.
            </text>
          )}
          <line
            x1="274"
            y1="213"
            x2={CENTER_X - 144}
            y2="213"
            stroke="#64748b"
            strokeWidth="2"
            markerEnd="url(#arrowSlate)"
          />
        </g>

        {/* ===================== NODE: BASE STATION (MIDDLE CENTER) ===================== */}
        <g
          className={canClick ? "nodeClickable" : "nodeDisabled"}
          onClick={() => canClick && onSelectAction(bs.action)}
          filter="url(#softShadow)"
        >
          <rect
            x={CENTER_X - 138}
            y="166"
            width="276"
            height="94"
            rx="14"
            fill={bsIsLast ? (lastDropped ? "#fef2f2" : "#f0fdf4") : "#ffffff"}
            stroke={
              bsIsLast
                ? lastDropped
                  ? "#dc2626"
                  : "#16a34a"
                : bsIsRec
                ? "#d97706"
                : "#c02034"
            }
            strokeWidth={bsIsLast || bsIsRec ? 2.8 : 1.8}
          />
          {/* Radio Tower + Server Icon */}
          <g transform={`translate(${CENTER_X - 126}, 178)`}>
            <circle cx="22" cy="17" r="4.5" fill="#b00c1c" />
            <path
              d="M14 10a12 12 0 0 0 0 14 M30 10a12 12 0 0 1 0 14"
              fill="none"
              stroke="#c02034"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <path
              d="M9 6a18 18 0 0 0 0 22 M35 6a18 18 0 0 1 0 22"
              fill="none"
              stroke="#e11d48"
              strokeWidth="1.5"
              opacity="0.5"
              strokeLinecap="round"
            />
            <path
              d="M22 22 L12 54 L32 54 Z"
              fill="#b00c1c"
              opacity="0.14"
              stroke="#b00c1c"
              strokeWidth="2"
            />
            <line x1="16" y1="41" x2="28" y2="41" stroke="#b00c1c" strokeWidth="1.8" />
            <rect x="7" y="54" width="30" height="12" rx="3" fill="#334155" />
            <circle cx="14" cy="60" r="1.8" fill="#4ade80" />
            <circle cx="20" cy="60" r="1.8" fill="#38bdf8" />
          </g>

          <text x={CENTER_X - 72} y="190" className="nodeTitle">
            Base Station (F0)
          </text>
          <text x={CENTER_X - 72} y="208" className="nodeSub">
            {bs.cpu_ghz.toFixed(1)} GHz · Q = {bs.queue_s.toFixed(2)}s
          </text>
          {/* Queue progress bar */}
          <rect x={CENTER_X - 72} y="217" width="188" height="7" rx="3.5" fill="#e2e8f0" />
          <rect
            x={CENTER_X - 72}
            y="217"
            width={Math.min(188, (bs.queue_s / 3.0) * 188)}
            height="7"
            rx="3.5"
            fill={queueColor(bs.queue_s)}
          />
          {bsCand && (
            <text
              x={CENTER_X - 72}
              y="244"
              className="nodeMetric"
              fill={bsCand.dropped ? "#dc2626" : "#15803d"}
            >
              {bsCand.total_delay_ms.toFixed(1)} ms
              {bsCand.q_value !== null ? ` · Q=${bsCand.q_value.toFixed(2)}` : ""}
            </text>
          )}
          {bsIsRec && (
            <g transform={`translate(${CENTER_X + 66}, 158)`}>
              <rect width="64" height="17" rx="8.5" fill="#d97706" />
              <text x="32" y="11.5" textAnchor="middle" className="pillWhite">
                ĐỀ XUẤT
              </text>
            </g>
          )}
        </g>

        {/* ===================== LAST STEP RECEIPT (RIGHT OF BS) ===================== */}
        <g filter="url(#softShadow)">
          <rect
            x="646"
            y="166"
            width="248"
            height="94"
            rx="12"
            fill="#ffffff"
            stroke={last_step ? (last_step.dropped ? "#fca5a5" : "#86efac") : "#e2e8f0"}
            strokeWidth="1.6"
          />
          <text x="660" y="186" className="cardMiniTitle">
            BƯỚC VỪA QUA
          </text>
          {last_step ? (
            <>
              <text x="660" y="206" className="monoBold" fill="#0f172a">
                #{last_step.step} → {last_step.label}
              </text>
              <text x="660" y="224" className="monoSmall">
                Trễ: {last_step.total_delay_ms.toFixed(1)} ms
              </text>
              <text
                x="660"
                y="245"
                className="monoBold"
                fill={last_step.dropped ? "#dc2626" : "#15803d"}
              >
                {last_step.dropped
                  ? `Quá hạn +${last_step.tolerance_ms.toFixed(1)} ms`
                  : "Đạt hạn chót"}
              </text>
            </>
          ) : (
            <text x="660" y="220" className="nodeSub">
              Chưa thực thi bước nào.
            </text>
          )}
        </g>

        {/* ===================== NODES: MOVING BUSES (BOTTOM TIER) ===================== */}
        {buses.map(({ v, x, y, facingRight }) => {
          const cand = candByAction.get(v.action);
          const isLast = lastAction === v.action;
          const isRec = recommended_action === v.action;
          const qRatio = Math.min(1, v.queue_s / 3.0);
          const headerFill = isLast
            ? lastDropped
              ? "#dc2626"
              : "#16a34a"
            : isRec
            ? "#d97706"
            : "#0284c7";

          return (
            <g
              key={v.id}
              transform={`translate(${x}, ${y})`}
              className={canClick ? "nodeClickable busGroup" : "nodeDisabled busGroup"}
              onClick={() => canClick && onSelectAction(v.action)}
              filter="url(#softShadow)"
            >
              {/* Bus body (128x52: x=-64..+64, y=-26..+26) */}
              <rect
                x="-64"
                y="-26"
                width="128"
                height="52"
                rx="10"
                fill={isLast ? (lastDropped ? "#fef2f2" : "#f0fdf4") : "#ffffff"}
                stroke={
                  isLast
                    ? lastDropped
                      ? "#dc2626"
                      : "#16a34a"
                    : isRec
                    ? "#d97706"
                    : "#38bdf8"
                }
                strokeWidth={isLast || isRec ? 2.6 : 1.5}
              />
              {/* Bus header strip */}
              <rect x="-64" y="-26" width="128" height="17" rx="9" fill={headerFill} />
              <rect x="-64" y="-14" width="128" height="5" fill={headerFill} />

              {/* Windshield on front side, header text on opposite side -> zero collision */}
              <rect
                x={facingRight ? "48" : "-58"}
                y="-22"
                width="10"
                height="9"
                rx="2"
                fill="#e0f2fe"
                opacity="0.92"
              />
              <text
                x={facingRight ? "-56" : "56"}
                y="-14"
                textAnchor={facingRight ? "start" : "end"}
                className="busHeaderText"
              >
                {v.id} · {v.distance_km.toFixed(2)} km
              </text>

              {/* Wheels */}
              <circle cx="-36" cy="26" r="5.5" fill="#0f172a" stroke="#e2e8f0" strokeWidth="2" />
              <circle cx="36" cy="26" r="5.5" fill="#0f172a" stroke="#e2e8f0" strokeWidth="2" />

              {/* Rate & Delay */}
              <text x="0" y="4" textAnchor="middle" className="busRateText">
                {v.rate_mbps.toFixed(0)} Mbps
                {cand ? ` · ${cand.total_delay_ms.toFixed(0)}ms` : ""}
              </text>

              {/* Queue bar */}
              <rect x="-54" y="10" width="108" height="5" rx="2.5" fill="#e2e8f0" />
              <rect
                x="-54"
                y="10"
                width={108 * qRatio}
                height="5"
                rx="2.5"
                fill={queueColor(v.queue_s)}
              />
              <text x="0" y="23" textAnchor="middle" className="busQueueText">
                Q={v.queue_s.toFixed(2)}s
              </text>

              {isRec && (
                <g transform="translate(-22, -38)">
                  <rect width="44" height="14" rx="7" fill="#d97706" />
                  <text x="22" y="10" textAnchor="middle" className="pillWhiteSmall">
                    CHỌN
                  </text>
                </g>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
};
