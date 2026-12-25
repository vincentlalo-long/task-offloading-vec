import React from "react";
import type { SeriesPoint } from "../types";

interface SingleProps {
  mode: "single";
  series: SeriesPoint[];
  policyLabel: string;
}

interface CompareProps {
  mode: "compare";
  leftSeries: SeriesPoint[];
  rightSeries: SeriesPoint[];
  leftLabel: string;
  rightLabel: string;
}

type Props = SingleProps | CompareProps;

const CW = 440;
const CH = 156;
const PL = 42;
const PR = 12;
const PT = 14;
const PB = 24;

function buildPath(
  pts: { x: number; y: number }[],
  maxX: number,
  maxY: number
): string {
  if (pts.length === 0) return "";
  const sx = (x: number) => PL + (x / Math.max(1, maxX)) * (CW - PL - PR);
  const sy = (y: number) => CH - PB - (y / Math.max(1e-6, maxY)) * (CH - PT - PB);
  return pts
    .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`)
    .join(" ");
}

function ChartFrame({
  title,
  unit,
  maxX,
  maxY,
  legend,
  children,
}: {
  title: string;
  unit: string;
  maxX: number;
  maxY: number;
  legend: { label: string; color: string; dashed?: boolean }[];
  children: React.ReactNode;
}) {
  const yTicks = [0, 0.5, 1];
  return (
    <div className="chartCard">
      <div className="chartHead">
        <span className="chartTitle">
          {title} <small>({unit})</small>
        </span>
        <div className="chartLegend">
          {legend.map((item) => (
            <span key={item.label} className="chartLegendItem">
              <i
                style={{
                  backgroundColor: item.dashed ? "transparent" : item.color,
                  borderBottom: item.dashed ? `2px dashed ${item.color}` : "none",
                }}
              />
              {item.label}
            </span>
          ))}
        </div>
      </div>
      <svg viewBox={`0 0 ${CW} ${CH}`} className="chartSvg">
        {yTicks.map((t) => {
          const y = CH - PB - t * (CH - PT - PB);
          const val = t * maxY;
          return (
            <g key={t}>
              <line x1={PL} y1={y} x2={CW - PR} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text x={PL - 6} y={y + 3} textAnchor="end" className="chartAxisText">
                {maxY >= 10 ? val.toFixed(0) : val.toFixed(2)}
              </text>
            </g>
          );
        })}
        <text x={PL} y={CH - 6} className="chartAxisText">
          0
        </text>
        <text x={CW - PR} y={CH - 6} textAnchor="end" className="chartAxisText">
          step {maxX}
        </text>
        {children}
      </svg>
    </div>
  );
}

export const LiveCharts: React.FC<Props> = (props) => {
  if (props.mode === "single") {
    const { series, policyLabel } = props;
    if (series.length < 2) {
      return (
        <div className="chartsGrid">
          <div className="chartCard emptyChartInline">
            Chạy ít nhất 2 bước để xem biểu đồ Mean Tolerance & Hàng đợi theo thời gian.
          </div>
        </div>
      );
    }
    const maxStep = Math.max(1, series[series.length - 1].step);
    const maxTol = Math.max(
      20,
      ...series.map((p) => p.cum_mean_tol_ms)
    ) * 1.12;
    const maxQ = Math.max(
      0.5,
      ...series.map((p) => Math.max(p.bs_queue_s, p.max_veh_queue_s))
    ) * 1.15;

    const tolPath = buildPath(
      series.map((p) => ({ x: p.step, y: p.cum_mean_tol_ms })),
      maxStep,
      maxTol
    );
    const bsQPath = buildPath(
      series.map((p) => ({ x: p.step, y: p.bs_queue_s })),
      maxStep,
      maxQ
    );
    const maxVehQPath = buildPath(
      series.map((p) => ({ x: p.step, y: p.max_veh_queue_s })),
      maxStep,
      maxQ
    );
    const avgVehQPath = buildPath(
      series.map((p) => ({ x: p.step, y: p.avg_veh_queue_s })),
      maxStep,
      maxQ
    );

    return (
      <div className="chartsGrid">
        <ChartFrame
          title="Mean Tolerance tích lũy"
          unit="ms"
          maxX={maxStep}
          maxY={maxTol}
          legend={[{ label: policyLabel, color: "#b00c1c" }]}
        >
          <path d={tolPath} fill="none" stroke="#b00c1c" strokeWidth="2.2" />
        </ChartFrame>

        <ChartFrame
          title="Diễn biến hàng đợi"
          unit="s"
          maxX={maxStep}
          maxY={maxQ}
          legend={[
            { label: "BS (F0)", color: "#b00c1c" },
            { label: "Max VS", color: "#0284c7" },
            { label: "Avg VS", color: "#0d9488", dashed: true },
          ]}
        >
          <path d={bsQPath} fill="none" stroke="#b00c1c" strokeWidth="1.9" />
          <path d={maxVehQPath} fill="none" stroke="#0284c7" strokeWidth="1.9" />
          <path d={avgVehQPath} fill="none" stroke="#0d9488" strokeWidth="1.5" strokeDasharray="4 3" />
        </ChartFrame>
      </div>
    );
  }

  // Compare mode
  const { leftSeries, rightSeries, leftLabel, rightLabel } = props;
  if (leftSeries.length < 2 || rightSeries.length < 2) {
    return (
      <div className="chartsGrid">
        <div className="chartCard emptyChartInline">
          Bấm +1 / +10 / Chạy để so sánh đường cong Tolerance & Hàng đợi giữa {leftLabel} và {rightLabel}.
        </div>
      </div>
    );
  }

  const maxStep = Math.max(
    1,
    leftSeries[leftSeries.length - 1].step,
    rightSeries[rightSeries.length - 1].step
  );
  const maxTol =
    Math.max(
      20,
      ...leftSeries.map((p) => p.cum_mean_tol_ms),
      ...rightSeries.map((p) => p.cum_mean_tol_ms)
    ) * 1.12;
  const maxQ =
    Math.max(
      0.5,
      ...leftSeries.map((p) => Math.max(p.bs_queue_s, p.max_veh_queue_s)),
      ...rightSeries.map((p) => Math.max(p.bs_queue_s, p.max_veh_queue_s))
    ) * 1.15;

  return (
    <div className="chartsGrid">
      <ChartFrame
        title="So sánh Mean Tolerance tích lũy"
        unit="ms"
        maxX={maxStep}
        maxY={maxTol}
        legend={[
          { label: leftLabel, color: "#b00c1c" },
          { label: rightLabel, color: "#0284c7" },
        ]}
      >
        <path
          d={buildPath(
            leftSeries.map((p) => ({ x: p.step, y: p.cum_mean_tol_ms })),
            maxStep,
            maxTol
          )}
          fill="none"
          stroke="#b00c1c"
          strokeWidth="2.3"
        />
        <path
          d={buildPath(
            rightSeries.map((p) => ({ x: p.step, y: p.cum_mean_tol_ms })),
            maxStep,
            maxTol
          )}
          fill="none"
          stroke="#0284c7"
          strokeWidth="2.3"
        />
      </ChartFrame>

      <ChartFrame
        title="So sánh hàng đợi lớn nhất (BS / VS)"
        unit="s"
        maxX={maxStep}
        maxY={maxQ}
        legend={[
          { label: leftLabel, color: "#b00c1c" },
          { label: rightLabel, color: "#0284c7" },
        ]}
      >
        <path
          d={buildPath(
            leftSeries.map((p) => ({
              x: p.step,
              y: Math.max(p.bs_queue_s, p.max_veh_queue_s),
            })),
            maxStep,
            maxQ
          )}
          fill="none"
          stroke="#b00c1c"
          strokeWidth="2"
        />
        <path
          d={buildPath(
            rightSeries.map((p) => ({
              x: p.step,
              y: Math.max(p.bs_queue_s, p.max_veh_queue_s),
            })),
            maxStep,
            maxQ
          )}
          fill="none"
          stroke="#0284c7"
          strokeWidth="2"
        />
      </ChartFrame>
    </div>
  );
};
