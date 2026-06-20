"use client";

import { useMemo, useState } from "react";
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
import type { WcoEloHistory } from "@/lib/supabase";

const COLORS = [
  "#34d399", "#60a5fa", "#f472b6", "#facc15",
  "#fb923c", "#a78bfa", "#2dd4bf", "#f87171",
];

export function EloChart({ history }: { history: WcoEloHistory[] }) {
  // Get all unique teams sorted by most recent rating
  const teams = useMemo(() => {
    if (history.length === 0) return [];
    const latest = new Map<string, number>();
    for (const h of history) {
      const cur = latest.get(h.team) ?? 0;
      if (!latest.has(h.team) || h.match_date > (history.find((x) => x.team === h.team && x.rating === cur)?.match_date ?? "")) {
        latest.set(h.team, h.rating);
      }
    }
    return [...latest.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([t]) => t);
  }, [history]);

  const [selected, setSelected] = useState<string[]>(() => teams.slice(0, 6));

  // Build chart data: {date, Team1: rating, Team2: rating, ...}
  const chartData = useMemo(() => {
    const filtered = history.filter((h) => selected.includes(h.team));
    const byDate = new Map<string, Record<string, number>>();
    for (const h of filtered) {
      if (!byDate.has(h.match_date)) byDate.set(h.match_date, {});
      byDate.get(h.match_date)![h.team] = Math.round(h.rating);
    }
    return [...byDate.entries()]
      .sort((a, b) => (a[0] < b[0] ? -1 : 1))
      .map(([date, vals]) => ({ date: date.slice(5), ...vals }));
  }, [history, selected]);

  if (history.length === 0) {
    return (
      <div className="flex h-[320px] items-center justify-center text-sm text-zinc-500">
        Elo history data not yet available.
      </div>
    );
  }

  const toggleTeam = (team: string) => {
    setSelected((prev) =>
      prev.includes(team)
        ? prev.length > 1 ? prev.filter((t) => t !== team) : prev
        : [...prev, team].slice(0, 8)
    );
  };

  return (
    <div>
      {/* Team selector */}
      <div className="mb-4 flex flex-wrap gap-1.5">
        {teams.slice(0, 32).map((team, i) => {
          const color = COLORS[selected.indexOf(team) % COLORS.length];
          const active = selected.includes(team);
          return (
            <button
              key={team}
              onClick={() => toggleTeam(team)}
              className={`rounded-full border px-2.5 py-0.5 text-xs transition-colors ${
                active
                  ? "border-transparent text-black"
                  : "border-zinc-700 text-zinc-500 hover:border-zinc-500 hover:text-zinc-300"
              }`}
              style={active ? { backgroundColor: color } : {}}
            >
              {team}
            </button>
          );
        })}
      </div>

      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={chartData} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
          <XAxis dataKey="date" stroke="#a1a1aa" fontSize={11} tickLine={false} />
          <YAxis
            stroke="#a1a1aa"
            fontSize={11}
            tickLine={false}
            domain={["auto", "auto"]}
          />
          <Tooltip
            contentStyle={{
              background: "#18181b",
              border: "1px solid #3f3f46",
              borderRadius: 8,
              color: "#fafafa",
              fontSize: 12,
            }}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          {selected.map((team, i) => (
            <Line
              key={team}
              type="monotone"
              dataKey={team}
              stroke={COLORS[i % COLORS.length]}
              strokeWidth={2}
              dot={false}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
