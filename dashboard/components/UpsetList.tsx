"use client";

import type { UpsetMatch } from "@/lib/supabase";

const pct = (x: number) => `${Math.round(x * 100)}%`;

export function UpsetList({ upsets }: { upsets: UpsetMatch[] }) {
  if (upsets.length === 0) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-8 text-center text-sm text-zinc-500">
        No upsets yet (winner had &lt;25% predicted probability).
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-zinc-800 bg-zinc-900/60 text-left text-xs text-zinc-500">
              <th className="px-4 py-3 font-medium">Match</th>
              <th className="px-4 py-3 font-medium">Stage</th>
              <th className="px-4 py-3 font-medium">Score</th>
              <th className="px-4 py-3 font-medium">Winner</th>
              <th className="px-4 py-3 text-right font-medium text-rose-400">Win prob</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/50">
            {upsets.map((m) => (
              <tr key={m.match_id} className="hover:bg-zinc-800/30 transition-colors">
                <td className="px-4 py-2.5">
                  <span className="text-zinc-200">{m.home_team}</span>
                  <span className="mx-1.5 text-zinc-600">vs</span>
                  <span className="text-zinc-200">{m.away_team}</span>
                </td>
                <td className="px-4 py-2.5 text-xs text-zinc-500">{m.stage}</td>
                <td className="px-4 py-2.5 font-mono font-bold text-zinc-100">
                  {m.home_goals}–{m.away_goals}
                </td>
                <td className="px-4 py-2.5 text-zinc-300">{m.winner}</td>
                <td className="px-4 py-2.5 text-right">
                  <span className="rounded bg-rose-900/60 px-2 py-0.5 text-xs font-semibold text-rose-300">
                    {pct(m.winner_prob)}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
