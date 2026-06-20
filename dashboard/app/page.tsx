import { Suspense } from "react";
import {
  getDashboardData,
  getAllMatches,
  getAllPredictions,
  getAllMatchDetails,
  getSimTeams,
  getEloHistory,
  getFeatures,
  enrichMatches,
  computeCalibration,
  computeGroupStandings,
  findUpsets,
  stageOrder,
} from "@/lib/supabase";
import { MatchExplorer } from "@/components/MatchExplorer";

export const dynamic = "force-dynamic";

/* ─── Suspend-safe search params wrapper ─────────────────────────── */

import type { SearchParams } from "next/dist/server/request/search-params";

export default async function Home({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const sp = await searchParams;
  const initialMatchId =
    typeof sp["match"] === "string" ? sp["match"] : null;

  // Fetch everything in parallel
  const [
    { kpis, series },
    matches,
    predictions,
    details,
    simTeams,
    eloHistory,
    features,
  ] = await Promise.all([
    getDashboardData(),
    getAllMatches(),
    getAllPredictions(),
    getAllMatchDetails(),
    getSimTeams(),
    getEloHistory(),
    getFeatures(),
  ]);

  const enriched = enrichMatches(matches, predictions);
  const calibration = computeCalibration(enriched);
  const groupStandingsMap = computeGroupStandings(matches, simTeams);
  const groupStandings = [...groupStandingsMap.entries()].sort((a, b) =>
    a[0].localeCompare(b[0])
  );
  const upsets = findUpsets(enriched);

  // Sort enriched by kickoff / match date for display
  const sortedEnriched = [...enriched].sort((a, b) => {
    const so = stageOrder(a.stage) - stageOrder(b.stage);
    if (so !== 0) return so;
    const da = a.kickoff_utc ?? a.match_date ?? "";
    const db = b.kickoff_utc ?? b.match_date ?? "";
    return da < db ? -1 : da > db ? 1 : 0;
  });

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="mx-auto max-w-5xl px-5 py-10">
        {/* Header */}
        <header className="mb-8">
          <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">
            World Cup Oracle
          </h1>
          <p className="mt-2 text-zinc-400">
            A hybrid prediction engine (Elo + Dixon-Coles goals model) for the
            2026 FIFA World Cup. Click any match to drill into lineups,
            scorelines, and stats.
          </p>
        </header>

        {/* Main explorer */}
        <Suspense fallback={<div className="text-zinc-500">Loading…</div>}>
          <MatchExplorer
            enriched={sortedEnriched}
            details={details}
            simTeams={simTeams}
            eloHistory={eloHistory}
            features={features}
            allMatches={matches}
            calibration={calibration}
            upsets={upsets}
            groupStandings={groupStandings}
            kpis={kpis}
            confSeries={series}
            initialMatchId={initialMatchId}
          />
        </Suspense>

        {/* Footer */}
        <footer className="mt-10 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 text-sm text-zinc-400">
          <p>
            <span className="font-medium text-zinc-300">How to read this:</span>{" "}
            click any match row to see the full detail view — prediction vs
            actual, scoreline probabilities, lineups, and stats. Use the filter
            bar to narrow by stage, team, or status. Share a selected match via
            URL (?match=id). Accuracy above ~52% is world-class for soccer; we
            judge mainly on{" "}
            <span className="text-zinc-200">RPS</span> (probability quality).
          </p>
        </footer>
      </div>
    </main>
  );
}
