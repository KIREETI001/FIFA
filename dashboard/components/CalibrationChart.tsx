"use client";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CalibrationPoint } from "@/lib/supabase";

export function CalibrationChart({ data }: { data: CalibrationPoint[] }) {
  if (data.length === 0) {
    return (
      <div className="flex h-[280px] items-center justify-center text-sm text-zinc-500">
        Not enough finished matches to compute calibration yet.
      </div>
    );
  }

  // Add perfect calibration reference as a data property
  const chart = data.map((d) => ({
    bin: d.bin,
    predicted: d.predicted,
    observed: d.observed,
    n: d.n,
    perfect: d.predicted,
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={chart} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
        <XAxis
          dataKey="predicted"
          stroke="#a1a1aa"
          fontSize={12}
          tickLine={false}
          label={{ value: "Predicted %", position: "insideBottom", offset: -2, fill: "#71717a", fontSize: 11 }}
          tickFormatter={(v) => `${v}%`}
          domain={[0, 100]}
        />
        <YAxis
          stroke="#a1a1aa"
          fontSize={12}
          tickLine={false}
          domain={[0, 100]}
          tickFormatter={(v) => `${v}%`}
          label={{ value: "Observed %", angle: -90, position: "insideLeft", offset: 16, fill: "#71717a", fontSize: 11 }}
        />
        <Tooltip
          contentStyle={{
            background: "#18181b",
            border: "1px solid #3f3f46",
            borderRadius: 8,
            color: "#fafafa",
            fontSize: 12,
          }}
          formatter={(value, name) => [
            value == null ? "—" : `${value}%`,
            name === "observed" ? "Observed freq." : name === "perfect" ? "Perfect calibration" : String(name),
          ]}
          labelFormatter={(label) => `Bin: ${label}`}
        />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {/* Perfect calibration diagonal */}
        <Line
          type="linear"
          dataKey="perfect"
          name="Perfect calibration"
          stroke="#3f3f46"
          strokeWidth={1.5}
          strokeDasharray="6 3"
          dot={false}
        />
        {/* Model calibration */}
        <Line
          type="monotone"
          dataKey="observed"
          name="Model (observed)"
          stroke="#34d399"
          strokeWidth={2.5}
          dot={{ r: 4, fill: "#34d399" }}
          activeDot={{ r: 6 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
