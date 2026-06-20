"use client";

import type { WcoSimTeam } from "@/lib/supabase";

const pct = (x: number) => `${Math.round(x * 100)}%`;

function Bar({ value, color }: { value: number; color: string }) {
  return (
    <div className="relative h-2 w-full overflow-hidden rounded-full bg-zinc-800">
      <div
        className={`absolute inset-y-0 left-0 rounded-full ${color}`}
        style={{ width: `${Math.max(value * 100, 1)}%` }}
      />
    </div>
  );
}

export function SimTable({ teams }: { teams: WcoSimTeam[] }) {
  if (teams.length === 0) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-8 text-center text-sm text-zinc-500">
        Simulation data not yet available.
      </div>
    );
  }

  const top = teams.slice(0, 32);

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-zinc-800 bg-zinc-900/80 text-left text-xs text-zinc-500">
              <th className="px-4 py-3 font-medium">#</th>
              <th className="px-4 py-3 font-medium">Team</th>
              <th className="px-4 py-3 font-medium">Group</th>
              <th className="px-4 py-3 text-right font-medium">Advance</th>
              <th className="px-4 py-3 text-right font-medium">Reach SF</th>
              <th className="px-4 py-3 text-right font-medium">Win title</th>
              <th className="px-4 py-3 font-medium min-w-[100px]">Title %</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/60">
            {top.map((t, i) => (
              <tr key={t.team} className="hover:bg-zinc-800/30 transition-colors">
                <td className="px-4 py-2.5 font-mono text-xs text-zinc-600">{i + 1}</td>
                <td className="px-4 py-2.5 font-medium text-zinc-100">{t.team}</td>
                <td className="px-4 py-2.5 text-zinc-400">{t.group_letter ?? "—"}</td>
                <td className="px-4 py-2.5 text-right tabular-nums text-zinc-300">{pct(t.p_group_advance)}</td>
                <td className="px-4 py-2.5 text-right tabular-nums text-zinc-300">{pct(t.p_reach_sf)}</td>
                <td className="px-4 py-2.5 text-right tabular-nums font-semibold text-zinc-100">
                  {pct(t.p_win_title)}
                </td>
                <td className="px-4 py-2.5">
                  <Bar
                    value={t.p_win_title}
                    color={
                      t.p_win_title > 0.15
                        ? "bg-emerald-500"
                        : t.p_win_title > 0.05
                        ? "bg-sky-500"
                        : "bg-zinc-500"
                    }
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
