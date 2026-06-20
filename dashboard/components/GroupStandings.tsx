"use client";

import type { StandingRow } from "@/lib/supabase";

const pct = (x: number | null) => (x == null ? "—" : `${Math.round(x * 100)}%`);

function GroupTable({ group, rows }: { group: string; rows: StandingRow[] }) {
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 overflow-hidden">
      <div className="border-b border-zinc-800 bg-zinc-900/60 px-4 py-2">
        <span className="text-xs font-semibold uppercase tracking-widest text-zinc-400">
          Group {group}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-zinc-800 text-left text-zinc-500">
              <th className="px-4 py-2 font-medium">Team</th>
              <th className="px-3 py-2 text-center font-medium">P</th>
              <th className="px-3 py-2 text-center font-medium">W</th>
              <th className="px-3 py-2 text-center font-medium">D</th>
              <th className="px-3 py-2 text-center font-medium">L</th>
              <th className="px-3 py-2 text-center font-medium">GF</th>
              <th className="px-3 py-2 text-center font-medium">GA</th>
              <th className="px-3 py-2 text-center font-medium">GD</th>
              <th className="px-3 py-2 text-center font-medium font-bold text-zinc-300">Pts</th>
              <th className="px-3 py-2 text-right font-medium text-emerald-500">Adv%</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/40">
            {rows.map((r, i) => (
              <tr
                key={r.team}
                className={`hover:bg-zinc-800/30 transition-colors ${
                  i < 2 ? "border-l-2 border-l-emerald-700/60" : ""
                }`}
              >
                <td className="px-4 py-1.5 font-medium text-zinc-200">{r.team}</td>
                <td className="px-3 py-1.5 text-center tabular-nums text-zinc-400">{r.played}</td>
                <td className="px-3 py-1.5 text-center tabular-nums text-zinc-400">{r.w}</td>
                <td className="px-3 py-1.5 text-center tabular-nums text-zinc-400">{r.d}</td>
                <td className="px-3 py-1.5 text-center tabular-nums text-zinc-400">{r.l}</td>
                <td className="px-3 py-1.5 text-center tabular-nums text-zinc-300">{r.gf}</td>
                <td className="px-3 py-1.5 text-center tabular-nums text-zinc-300">{r.ga}</td>
                <td className={`px-3 py-1.5 text-center tabular-nums ${r.gd > 0 ? "text-emerald-400" : r.gd < 0 ? "text-rose-400" : "text-zinc-400"}`}>
                  {r.gd > 0 ? `+${r.gd}` : r.gd}
                </td>
                <td className="px-3 py-1.5 text-center tabular-nums font-bold text-zinc-100">{r.pts}</td>
                <td className="px-3 py-1.5 text-right tabular-nums text-emerald-400">{pct(r.p_advance)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function GroupStandings({
  standings,
}: {
  standings: [string, StandingRow[]][];
}) {
  if (standings.length === 0) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-8 text-center text-sm text-zinc-500">
        Group standings not yet available.
      </div>
    );
  }

  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {standings.map(([group, rows]) => (
        <GroupTable key={group} group={group} rows={rows} />
      ))}
    </div>
  );
}
