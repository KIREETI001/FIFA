"use client";

import type { EnrichedMatch, WcoMatchDetail, WcoFeature, PlayerStat, Scorer, Outcome } from "@/lib/supabase";
import { predictedScore } from "@/lib/supabase";

/* ─── helpers ─────────────────────────────────────────────────── */

const pct = (x: number) => `${Math.round(x * 100)}%`;
const OUTCOME_LABEL: Record<string, string> = { H: "Home win", D: "Draw", A: "Away win" };

function fmtUTC(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} UTC`;
}

/* ─── Predicted score headline ─────────────────────────────────── */

const OUTCOME_LABEL_SHORT: Record<string, string> = {
  H: "Home-win",
  D: "Draw",
  A: "Away-win",
};

function PredictedScoreHeadline({
  feature,
  predictedOutcome,
  match,
}: {
  feature: WcoFeature | null;
  predictedOutcome: Outcome | null | undefined;
  match: EnrichedMatch;
}) {
  if (!predictedOutcome) return null;

  const top = feature?.payload?.top ?? null;
  const ps = predictedScore(top, predictedOutcome);

  if (!ps) return null;

  // Also compute raw most-likely (top[0]) for context note
  const rawTop = top && top.length > 0 ? top[0] : null;
  const alignedWithTop =
    rawTop && rawTop[0] === ps.home && rawTop[1] === ps.away;

  const isPlayed = match.status === "finished" && match.home_goals != null;
  const exactHit =
    isPlayed &&
    match.home_goals === ps.home &&
    match.away_goals === ps.away;

  return (
    <div className="rounded-xl border border-emerald-700/40 bg-emerald-950/30 px-5 py-4">
      <div className="text-[10px] uppercase tracking-wider text-emerald-500/70">Predicted score</div>
      <div className="mt-1 flex flex-wrap items-baseline gap-3">
        <span className="font-mono text-4xl font-black text-emerald-300">
          {ps.home}–{ps.away}
        </span>
        <span className="text-sm text-zinc-400">
          ({pct(ps.prob)} — most likely {OUTCOME_LABEL_SHORT[predictedOutcome]} scoreline)
        </span>
        {!alignedWithTop && rawTop && (
          <span className="text-xs text-zinc-500">
            · raw top: {rawTop[0]}–{rawTop[1]} ({pct(rawTop[2])})
          </span>
        )}
      </div>
      {isPlayed && (
        <div className="mt-2 flex items-center gap-2 text-sm">
          <span className="text-zinc-400">Actual:</span>
          <span className="font-mono font-bold text-zinc-100">
            {match.home_goals}–{match.away_goals}
          </span>
          {exactHit ? (
            <span className="rounded bg-emerald-800/60 px-2 py-0.5 text-xs font-semibold text-emerald-300">
              ✓ Exact score hit
            </span>
          ) : (
            <span className="rounded bg-zinc-800/60 px-2 py-0.5 text-xs text-zinc-500">
              ✗ Score missed
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/* ─── Prediction vs actual ─────────────────────────────────────── */

function PredVsActual({ match }: { match: EnrichedMatch }) {
  const pred = match.prediction;
  if (!pred) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 text-sm text-zinc-500">
        No prediction available for this match.
      </div>
    );
  }

  const segs = [
    { k: "H", label: "Home win", w: pred.p_home, c: "bg-emerald-600" },
    { k: "D", label: "Draw", w: pred.p_draw, c: "bg-zinc-600" },
    { k: "A", label: "Away win", w: pred.p_away, c: "bg-sky-600" },
  ];

  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {/* Prediction */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
        <div className="mb-2 text-[10px] uppercase tracking-wider text-zinc-500">Prediction</div>
        <div className="mb-2 flex h-7 overflow-hidden rounded-lg text-[10px] font-semibold text-white/90">
          {segs.map((s) => (
            <div
              key={s.k}
              className={`${s.c} flex items-center justify-center ${pred.predicted_outcome === s.k ? "ring-2 ring-inset ring-white/80" : ""}`}
              style={{ width: `${Math.max(s.w * 100, 5)}%` }}
              title={`${s.label}: ${pct(s.w)}`}
            >
              {s.w > 0.14 ? pct(s.w) : ""}
            </div>
          ))}
        </div>
        <div className="text-sm text-zinc-200">
          Pick: <span className="font-medium text-zinc-50">{OUTCOME_LABEL[pred.predicted_outcome]}</span>
          <span className="ml-2 text-zinc-500">
            ({pct({ H: pred.p_home, D: pred.p_draw, A: pred.p_away }[pred.predicted_outcome])})
          </span>
        </div>
        <div className="mt-1.5 flex gap-4 text-xs text-zinc-500">
          <span>H {pct(pred.p_home)}</span>
          <span>D {pct(pred.p_draw)}</span>
          <span>A {pct(pred.p_away)}</span>
        </div>
        <div className="mt-2 text-[10px] text-zinc-600">Updated {fmtUTC(pred.updated_at)}</div>
      </div>

      {/* Actual result */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
        <div className="mb-2 text-[10px] uppercase tracking-wider text-zinc-500">Actual result</div>
        {match.status === "finished" && match.home_goals != null ? (
          <>
            <div className="flex items-center gap-3">
              <span className="rounded-lg bg-zinc-800 px-4 py-1.5 text-2xl font-bold tabular-nums text-zinc-50">
                {match.home_goals}
                <span className="mx-1.5 text-zinc-500">–</span>
                {match.away_goals}
              </span>
              {match.actual_outcome && (
                <div>
                  <div className="text-sm text-zinc-200">{OUTCOME_LABEL[match.actual_outcome]}</div>
                  {match.correct != null && (
                    <div className={`text-xs font-semibold ${match.correct ? "text-emerald-400" : "text-rose-400"}`}>
                      {match.correct ? "✓ Correct pick" : "✗ Missed"}
                    </div>
                  )}
                </div>
              )}
            </div>
            <div className="mt-2 text-[10px] text-zinc-600">Data pulled {fmtUTC(match.updated_at)}</div>
          </>
        ) : (
          <div className="text-sm text-zinc-500">
            <div>Scheduled: <span className="text-zinc-300">{fmtUTC(match.kickoff_utc)}</span></div>
            <div className="mt-1 text-xs text-zinc-600">Result not yet available</div>
          </div>
        )}
      </div>
    </div>
  );
}

/* ─── Scoreline grid ───────────────────────────────────────────── */

function ScorelineGrid({ feature }: { feature: WcoFeature | null }) {
  if (!feature || !feature.payload?.top || feature.payload.top.length === 0) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 text-sm text-zinc-500">
        Scoreline probabilities not yet available.
      </div>
    );
  }

  const top = feature.payload.top.slice(0, 12);
  const maxProb = Math.max(...top.map((t) => t[2]));

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 text-[10px] uppercase tracking-wider text-zinc-500">Top scorelines</div>
      <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 sm:grid-cols-3">
        {top.map(([h, a, prob], i) => (
          <div key={i} className="flex items-center gap-2">
            <span className="w-10 text-center font-mono text-sm font-semibold text-zinc-100">
              {h}–{a}
            </span>
            <div className="relative h-3 flex-1 overflow-hidden rounded-full bg-zinc-800">
              <div
                className="absolute inset-y-0 left-0 rounded-full bg-emerald-600/70"
                style={{ width: `${(prob / maxProb) * 100}%` }}
              />
            </div>
            <span className="w-10 text-right text-xs text-zinc-400">{pct(prob)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ─── HT / FT scores ──────────────────────────────────────────── */

function HtFtRow({ detail }: { detail: WcoMatchDetail }) {
  const hasHt = detail.ht_home != null && detail.ht_away != null;
  const hasFt = detail.ft_home != null && detail.ft_away != null;

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 text-[10px] uppercase tracking-wider text-zinc-500">Score timeline</div>
      <div className="flex gap-8">
        <div className="text-center">
          <div className="text-[10px] uppercase tracking-wider text-zinc-600">Half time</div>
          <div className="mt-1 font-mono text-2xl font-bold text-zinc-100">
            {hasHt ? `${detail.ht_home}–${detail.ht_away}` : "—"}
          </div>
        </div>
        <div className="text-center">
          <div className="text-[10px] uppercase tracking-wider text-zinc-600">Full time</div>
          <div className="mt-1 font-mono text-2xl font-bold text-zinc-100">
            {hasFt ? `${detail.ft_home}–${detail.ft_away}` : "—"}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ─── Scorers ──────────────────────────────────────────────────── */

function Scorers({
  scorers,
  homeTeam,
  awayTeam,
}: {
  scorers: Scorer[];
  homeTeam: string;
  awayTeam: string;
}) {
  if (scorers.length === 0) return null;
  const sorted = [...scorers].sort((a, b) => Number(a.minute) - Number(b.minute));
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 text-[10px] uppercase tracking-wider text-zinc-500">Goal scorers</div>
      <div className="space-y-1">
        {sorted.map((s, i) => (
          <div key={i} className={`flex items-center gap-2 text-sm ${s.team === "home" ? "justify-start" : "justify-end"}`}>
            {s.team === "home" ? (
              <>
                <span className="w-8 rounded bg-zinc-800 px-1 py-0.5 text-center text-[10px] font-mono text-zinc-400">{s.minute}'</span>
                <span className="text-zinc-200">{s.player}</span>
                <span className="text-xs text-zinc-600">({homeTeam})</span>
              </>
            ) : (
              <>
                <span className="text-xs text-zinc-600">({awayTeam})</span>
                <span className="text-zinc-200">{s.player}</span>
                <span className="w-8 rounded bg-zinc-800 px-1 py-0.5 text-center text-[10px] font-mono text-zinc-400">{s.minute}'</span>
              </>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}

/* ─── Player list ──────────────────────────────────────────────── */

function PlayerList({ players, label }: { players: PlayerStat[]; label: string }) {
  const starters = players.filter((p) => p.starter);
  const subs = players.filter((p) => !p.starter);
  return (
    <div>
      <div className="mb-2 text-[10px] uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="space-y-0.5">
        {starters.map((pl, i) => (
          <div key={i} className="flex items-center gap-2 rounded px-2 py-1 text-xs hover:bg-zinc-800/50">
            <span className="w-5 text-right font-mono text-zinc-600">{pl.jersey ?? "—"}</span>
            <span className="w-10 rounded bg-zinc-800 px-1 text-center text-[9px] text-zinc-400">{pl.pos}</span>
            <span className="flex-1 text-zinc-200">{pl.name}</span>
          </div>
        ))}
        {subs.length > 0 && (
          <>
            <div className="my-1 border-t border-zinc-800 pt-1 text-[9px] uppercase tracking-wider text-zinc-600 px-2">Subs</div>
            {subs.map((pl, i) => (
              <div key={i} className="flex items-center gap-2 rounded px-2 py-1 text-xs hover:bg-zinc-800/50 opacity-70">
                <span className="w-5 text-right font-mono text-zinc-600">{pl.jersey ?? "—"}</span>
                <span className="w-10 rounded bg-zinc-800 px-1 text-center text-[9px] text-zinc-400">{pl.pos}</span>
                <span className="flex-1 text-zinc-200">{pl.name}</span>
              </div>
            ))}
          </>
        )}
      </div>
    </div>
  );
}

/* ─── Lineups ──────────────────────────────────────────────────── */

function LineupSection({
  detail,
  homeTeam,
  awayTeam,
}: {
  detail: WcoMatchDetail;
  homeTeam: string;
  awayTeam: string;
}) {
  const lineups = detail.payload?.lineups;
  if (!lineups) {
    return (
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 text-sm text-zinc-500">
        Lineup data not available.
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="text-[10px] uppercase tracking-wider text-zinc-500">Lineups</div>
        <span
          className={`rounded px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
            detail.kind === "actual"
              ? "bg-emerald-900/60 text-emerald-300"
              : "bg-sky-900/60 text-sky-300"
          }`}
        >
          {detail.kind === "actual" ? "Actual" : "Projected"}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2">
            <span className="text-sm font-semibold text-zinc-100">{homeTeam}</span>
            {detail.formation_home && (
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-mono text-zinc-400">
                {detail.formation_home}
              </span>
            )}
          </div>
          <PlayerList players={lineups.home ?? []} label="" />
        </div>
        <div>
          <div className="mb-2 flex items-center gap-2">
            <span className="text-sm font-semibold text-zinc-100">{awayTeam}</span>
            {detail.formation_away && (
              <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-mono text-zinc-400">
                {detail.formation_away}
              </span>
            )}
          </div>
          <PlayerList players={lineups.away ?? []} label="" />
        </div>
      </div>
      {detail.kind === "projected" && (
        <div className="mt-3 rounded-lg bg-sky-950/40 px-3 py-2 text-xs text-sky-400">
          Projected from latest lineup / model — actual players TBC
        </div>
      )}
    </div>
  );
}

/* ─── Player stats table ───────────────────────────────────────── */

function PlayerStatsTable({ detail }: { detail: WcoMatchDetail }) {
  if (detail.kind !== "actual") return null;
  const lineups = detail.payload?.lineups;
  if (!lineups) return null;

  const allPlayers = [
    ...lineups.home.map((p) => ({ ...p, team: "home" as const })),
    ...lineups.away.map((p) => ({ ...p, team: "away" as const })),
  ].filter(
    (p) =>
      (p.stats.saves ?? 0) > 0 ||
      (p.stats.shotsOnTarget ?? 0) > 0 ||
      (p.stats.goalAssists ?? 0) > 0 ||
      (p.stats.yellowCards ?? 0) > 0 ||
      (p.stats.redCards ?? 0) > 0 ||
      (p.stats.foulsCommitted ?? 0) > 0
  );

  if (allPlayers.length === 0) return null;

  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 text-[10px] uppercase tracking-wider text-zinc-500">Player stats</div>
      <div className="overflow-x-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-zinc-800 text-left text-zinc-500">
              <th className="pb-2 pr-3 font-medium">Player</th>
              <th className="pb-2 px-2 text-center font-medium">Pos</th>
              <th className="pb-2 px-2 text-center font-medium">SoT</th>
              <th className="pb-2 px-2 text-center font-medium">Ast</th>
              <th className="pb-2 px-2 text-center font-medium">Sv</th>
              <th className="pb-2 px-2 text-center font-medium">YC</th>
              <th className="pb-2 px-2 text-center font-medium">RC</th>
              <th className="pb-2 pl-2 text-center font-medium">Fouls</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/50">
            {allPlayers.map((p, i) => (
              <tr key={i} className="hover:bg-zinc-800/30">
                <td className="py-1 pr-3 text-zinc-200">{p.name}</td>
                <td className="py-1 px-2 text-center text-zinc-500">{p.pos}</td>
                <td className="py-1 px-2 text-center text-zinc-300">{p.stats.shotsOnTarget ?? "—"}</td>
                <td className="py-1 px-2 text-center text-zinc-300">{p.stats.goalAssists ?? "—"}</td>
                <td className="py-1 px-2 text-center text-zinc-300">{p.stats.saves ?? "—"}</td>
                <td className="py-1 px-2 text-center">
                  {(p.stats.yellowCards ?? 0) > 0 ? (
                    <span className="rounded bg-yellow-500 px-1 py-0.5 text-[9px] font-bold text-black">
                      {p.stats.yellowCards}
                    </span>
                  ) : "—"}
                </td>
                <td className="py-1 px-2 text-center">
                  {(p.stats.redCards ?? 0) > 0 ? (
                    <span className="rounded bg-rose-500 px-1 py-0.5 text-[9px] font-bold text-white">
                      {p.stats.redCards}
                    </span>
                  ) : "—"}
                </td>
                <td className="py-1 pl-2 text-center text-zinc-400">{p.stats.foulsCommitted ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ─── Main detail panel ────────────────────────────────────────── */

export function MatchDetailPanel({
  match,
  detail,
  feature,
}: {
  match: EnrichedMatch;
  detail: WcoMatchDetail | null;
  feature: WcoFeature | null;
}) {
  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 px-5 py-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-zinc-800 px-2 py-0.5 text-[10px] uppercase tracking-wider text-zinc-400">
            {match.stage}
          </span>
          {match.group_letter && (
            <span className="rounded bg-zinc-800 px-2 py-0.5 text-[10px] uppercase tracking-wider text-zinc-400">
              Group {match.group_letter}
            </span>
          )}
          <span className="text-xs text-zinc-500">{match.match_date ?? "Date TBD"}</span>
        </div>
        <h2 className="mt-2 text-xl font-bold text-zinc-50">
          {match.home_team} <span className="text-zinc-500">vs</span> {match.away_team}
        </h2>
        {match.status === "finished" && match.home_goals != null && (
          <div className="mt-1 font-mono text-4xl font-black text-zinc-100">
            {match.home_goals}
            <span className="mx-2 text-zinc-600">–</span>
            {match.away_goals}
          </div>
        )}
      </div>

      {/* Predicted score headline — prominent, above the prob bars */}
      <PredictedScoreHeadline
        feature={feature}
        predictedOutcome={match.prediction?.predicted_outcome}
        match={match}
      />

      {/* Prediction vs Actual */}
      <PredVsActual match={match} />

      {/* Scoreline probabilities */}
      <ScorelineGrid feature={feature} />

      {/* HT / FT */}
      {detail && <HtFtRow detail={detail} />}

      {/* Scorers */}
      {detail?.payload?.scorers && detail.payload.scorers.length > 0 && (
        <Scorers
          scorers={detail.payload.scorers}
          homeTeam={match.home_team}
          awayTeam={match.away_team}
        />
      )}

      {/* Lineups */}
      {detail ? (
        <LineupSection detail={detail} homeTeam={match.home_team} awayTeam={match.away_team} />
      ) : (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 text-sm text-zinc-500">
          Lineup data not yet available.
        </div>
      )}

      {/* Player stats */}
      {detail && <PlayerStatsTable detail={detail} />}
    </div>
  );
}
