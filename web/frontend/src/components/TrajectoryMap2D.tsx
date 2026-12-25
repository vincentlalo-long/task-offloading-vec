import React, { useMemo } from "react";
import type { SimSnapshot } from "../types";

interface Props {
  snapshot: SimSnapshot;
  onSelectAction: (action: number) => void;
  disabled?: boolean;
}

const VEHICLE_COLORS = [
  "#0284c7",
  "#0d9488",
  "#d97706",
  "#7c3aed",
  "#16a34a",
  "#db2777",
  "#ea580c",
];

const W = 920;
const H = 500;
const PAD = 56;

export const TrajectoryMap2D: React.FC<Props> = ({ snapshot, onSelectAction, disabled }) => {
  const { vehicles, mobility_bounds, recommended_action, last_step, done } = snapshot;
  const canClick = !disabled && !done;

  const { projectX, projectY, bounds } = useMemo(() => {
    let minX = mobility_bounds.min_x;
    let maxX = mobility_bounds.max_x;
    let minY = mobility_bounds.min_y;
    let maxY = mobility_bounds.max_y;

    // Tighten around active vehicle routes/positions if available
    const xs: number[] = [];
    const ys: number[] = [];
    for (const v of vehicles) {
      if (v.x != null && v.y != null) {
        xs.push(v.x);
        ys.push(v.y);
      }
      for (const p of v.route_xy) {
        xs.push(p[0]);
        ys.push(p[1]);
      }
    }
    if (xs.length >= 2) {
      minX = Math.min(...xs);
      maxX = Math.max(...xs);
      minY = Math.min(...ys);
      maxY = Math.max(...ys);
    }

    const spanX = Math.max(1e-3, maxX - minX);
    const spanY = Math.max(1e-3, maxY - minY);
    const padX = spanX * 0.1;
    const padY = spanY * 0.12;
    const b = {
      minX: minX - padX,
      maxX: maxX + padX,
      minY: minY - padY,
      maxY: maxY + padY,
    };

    const px = (x: number) => PAD + ((x - b.minX) / (b.maxX - b.minX)) * (W - 2 * PAD);
    const py = (y: number) => H - PAD - ((y - b.minY) / (b.maxY - b.minY)) * (H - 2 * PAD);
    return { projectX: px, projectY: py, bounds: b };
  }, [vehicles, mobility_bounds]);

  if (!mobility_bounds.has_xy || vehicles.length === 0) {
    return (
      <div className="emptyChartBox">
        Không có dữ liệu tọa độ 2D cho kịch bản hiện tại ({vehicles.length} xe).
      </div>
    );
  }

  const gridLines = [0, 0.25, 0.5, 0.75, 1];
  const lastAction = last_step?.action ?? null;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="topologySvg"
      role="img"
      aria-label="Bản đồ quỹ đạo GPS 2D của các xe buýt"
    >
      <rect x="0" y="0" width={W} height={H} rx="12" fill="#f8fafc" stroke="#e2e8f0" />

      {/* Coordinate grid */}
      {gridLines.map((t) => {
        const gx = PAD + t * (W - 2 * PAD);
        const gy = PAD + t * (H - 2 * PAD);
        const vx = bounds.minX + t * (bounds.maxX - bounds.minX);
        const vy = bounds.maxY - t * (bounds.maxY - bounds.minY);
        return (
          <g key={t}>
            <line x1={gx} y1={PAD} x2={gx} y2={H - PAD} stroke="#e2e8f0" strokeWidth="1" />
            <line x1={PAD} y1={gy} x2={W - PAD} y2={gy} stroke="#e2e8f0" strokeWidth="1" />
            <text x={gx} y={H - 26} textAnchor="middle" className="roadTick">
              {vx.toFixed(1)}
            </text>
            <text x={PAD - 8} y={gy + 3} textAnchor="end" className="roadTick">
              {vy.toFixed(1)}
            </text>
          </g>
        );
      })}

      <text x="18" y="26" className="tierTag" fill="#334155">
        QUỸ ĐẠO GPS 2D THỰC TẾ (X, Y) · t = {snapshot.time_s.toFixed(1)}s
      </text>

      {/* Route polylines & active trails */}
      {vehicles.map((v, idx) => {
        const color = VEHICLE_COLORS[idx % VEHICLE_COLORS.length];
        const routePts = v.route_xy.map(([rx, ry]) => `${projectX(rx).toFixed(1)},${projectY(ry).toFixed(1)}`).join(" ");
        const trailPts = v.trail_xy.map(([tx, ty]) => `${projectX(tx).toFixed(1)},${projectY(ty).toFixed(1)}`).join(" ");
        return (
          <g key={`path-${v.id}`}>
            {v.route_xy.length >= 2 && (
              <polyline
                points={routePts}
                fill="none"
                stroke={color}
                strokeWidth="1.6"
                strokeDasharray="4 4"
                opacity="0.32"
              />
            )}
            {v.trail_xy.length >= 2 && (
              <polyline points={trailPts} fill="none" stroke={color} strokeWidth="3.2" opacity="0.82" />
            )}
          </g>
        );
      })}

      {/* Bus markers */}
      {vehicles.map((v, idx) => {
        if (v.x == null || v.y == null) return null;
        const cx = projectX(v.x);
        const cy = projectY(v.y);
        const color = VEHICLE_COLORS[idx % VEHICLE_COLORS.length];
        const isLast = lastAction === v.action;
        const isRec = recommended_action === v.action;

        return (
          <g
            key={`marker-${v.id}`}
            transform={`translate(${cx}, ${cy})`}
            className={canClick ? "nodeClickable busGroup" : "nodeDisabled busGroup"}
            onClick={() => canClick && onSelectAction(v.action)}
          >
            {(isLast || isRec) && (
              <circle
                r="22"
                fill="none"
                stroke={isLast ? (last_step?.dropped ? "#dc2626" : "#16a34a") : "#d97706"}
                strokeWidth="2.5"
                strokeDasharray={isRec && !isLast ? "4 3" : undefined}
              />
            )}
            <circle
              r="14"
              fill={color}
              stroke="#ffffff"
              strokeWidth="2.5"
            />
            <text y="3.5" textAnchor="middle" fill="#ffffff" fontSize="10" fontWeight="800">
              {v.id}
            </text>

            {/* Compact label pill */}
            <g transform="translate(18, -16)">
              <rect
                width="108"
                height="32"
                rx="6"
                fill="#ffffff"
                stroke="#cbd5e1"
                strokeWidth="1.2"
                opacity="0.94"
              />
              <text x="7" y="13" className="monoBold" fill="#0f172a">
                d={v.distance_km.toFixed(2)}km · {v.rate_mbps.toFixed(0)}M
              </text>
              <text x="7" y="25" className="monoSmall" fill="#475569">
                Q={v.queue_s.toFixed(2)}s
              </text>
            </g>
          </g>
        );
      })}
    </svg>
  );
};
