export default function Sparkline({
  points,
  height = 72,
  stroke = "var(--color-accent)",
  format = (v: number) => v.toFixed(5),
  emptyText = "loss curve appears after the first steps",
}: {
  points: [number, number][];
  height?: number;
  stroke?: string;
  format?: (v: number) => string;
  emptyText?: string;
}) {
  if (points.length < 2)
    return <div className="text-xs text-muted">{emptyText}</div>;

  const w = 320;
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const xmin = Math.min(...xs);
  const xmax = Math.max(...xs);
  const ymin = Math.min(...ys);
  const ymax = Math.max(...ys);
  const spanX = xmax - xmin || 1;
  const spanY = ymax - ymin || 1;
  const px = (x: number) => 4 + ((x - xmin) / spanX) * (w - 40);
  const py = (y: number) => 6 + (1 - (y - ymin) / spanY) * (height - 14);
  const path = points
    .map(([x, y], i) => `${i ? "L" : "M"}${px(x).toFixed(1)},${py(y).toFixed(1)}`)
    .join(" ");
  const last = points[points.length - 1];

  return (
    <svg viewBox={`0 0 ${w} ${height}`} className="w-full" style={{ height }}>
      <path d={path} fill="none" stroke={stroke} strokeWidth="1.5" />
      <circle cx={px(last[0])} cy={py(last[1])} r="2.5" fill={stroke} />
      <text x={w - 4} y={12} textAnchor="end" fontSize="10" fill="var(--color-muted)">
        {format(last[1])}
      </text>
      <text x={4} y={height - 2} fontSize="10" fill="var(--color-muted)">
        step {xmin}
      </text>
      <text x={w - 4} y={height - 2} textAnchor="end" fontSize="10" fill="var(--color-muted)">
        step {xmax}
      </text>
    </svg>
  );
}
