"use client";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ConfPoint } from "@/lib/supabase";

/** Line chart: the model's average confidence per matchday over time,
 *  with the day's actual accuracy overlaid (played days only). */
export function ConfidenceTrend({ data }: { data: ConfPoint[] }) {
  const chart = data.map((d) => ({
    date: d.date.slice(5), // MM-DD
    confidence: Math.round(d.confidence * 100),
    accuracy: d.accuracy == null ? null : Math.round(d.accuracy * 100),
  }));
  return (
    <ResponsiveContainer width="100%" height={280}>
      <LineChart data={chart} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
        <XAxis dataKey="date" stroke="#a1a1aa" fontSize={12} tickLine={false} />
        <YAxis
          stroke="#a1a1aa"
          fontSize={12}
          tickLine={false}
          domain={[0, 100]}
          tickFormatter={(v) => `${v}%`}
        />
        <Tooltip
          contentStyle={{ background: "#18181b", border: "1px solid #3f3f46", borderRadius: 8, color: "#fafafa" }}
          formatter={(value, name) => [value == null ? "—" : `${value}%`, name as string]}
        />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Line
          type="monotone"
          dataKey="confidence"
          name="Avg model confidence"
          stroke="#34d399"
          strokeWidth={2}
          dot={{ r: 3 }}
        />
        <Line
          type="monotone"
          dataKey="accuracy"
          name="Actual accuracy (played)"
          stroke="#60a5fa"
          strokeWidth={2}
          strokeDasharray="5 4"
          dot={{ r: 3 }}
          connectNulls
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
