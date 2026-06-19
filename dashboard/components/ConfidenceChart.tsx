"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Bucket } from "@/lib/supabase";

export function ConfidenceChart({ data }: { data: Bucket[] }) {
  const chart = data.map((d) => ({ ...d, pct: Math.round(d.accuracy * 100) }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={chart} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
        <XAxis dataKey="bucket" stroke="#a1a1aa" fontSize={12} tickLine={false} />
        <YAxis
          stroke="#a1a1aa"
          fontSize={12}
          tickLine={false}
          domain={[0, 100]}
          tickFormatter={(v) => `${v}%`}
        />
        <Tooltip
          contentStyle={{ background: "#18181b", border: "1px solid #3f3f46", borderRadius: 8, color: "#fafafa" }}
          formatter={(value, _name, item) => [
            `${Math.round(Number(value))}% correct (${(item as { payload?: { n?: number } })?.payload?.n ?? 0} games)`,
            "Accuracy",
          ]}
        />
        <Bar dataKey="pct" radius={[6, 6, 0, 0]}>
          {chart.map((d, i) => (
            <Cell key={i} fill={d.pct >= 50 ? "#34d399" : "#fbbf24"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
