import { getDashboardData, type Row } from "@/lib/supabase";
import { ConfidenceChart } from "@/components/ConfidenceChart";

export const dynamic = "force-dynamic";

const pct = (x: number) => `${Math.round(x * 100)}%`;
const OUTCOME_LABEL: Record<string, string> = { H: "Home win", D: "Draw", A: "Away win" };

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
      <div className="text-xs uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="mt-1 text-3xl font-semibold text-zinc-50">{value}</div>
      {sub && <div className="mt-1 text-xs text-zinc-400">{sub}</div>}
    </div>
  );
}

function ProbBar({ row }: { row: Row }) {
  const segs = [
    { k: "H", w: row.p_home, c: "bg-emerald-500" },
    { k: "D", w: row.p_draw, c: "bg-zinc-500" },
    { k: "A", w: row.p_away, c: "bg-sky-500" },
  ];
  return (
    <div className="flex h-7 w-full overflow-hidden rounded-md text-[11px] font-medium text-white/90">
      {segs.map((s) => (
        <div
          key={s.k}
          className={`${s.c} flex items-center justify-center ${
            row.predicted_outcome === s.k ? "ring-2 ring-inset ring-white/80" : ""
          }`}
          style={{ width: `${Math.max(s.w * 100, 6)}%` }}
          title={`${OUTCOME_LABEL[s.k]}: ${pct(s.w)}`}
        >
          {s.w > 0.12 ? pct(s.w) : ""}
        </div>
      ))}
    </div>
  );
}

function pickLabel(row: Row) {
  const p = { H: row.p_home, D: row.p_draw, A: row.p_away }[row.predicted_outcome];
  return `Our pick: ${OUTCOME_LABEL[row.predicted_outcome]} (${pct(p ?? 0)})`;
}

/** Finished match: prominent scoreline with the winner emphasized. */
function FinishedCard({ row }: { row: Row }) {
  const homeWon = (row.home_goals ?? 0) > (row.away_goals ?? 0);
  const awayWon = (row.away_goals ?? 0) > (row.home_goals ?? 0);
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 flex items-center justify-between text-xs text-zinc-500">
        <span>{row.match_date}</span>
        {row.correct ? (
          <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-medium text-emerald-400">✓ hit</span>
        ) : (
          <span className="rounded-full bg-rose-500/15 px-2.5 py-0.5 font-medium text-rose-400">✗ miss</span>
        )}
      </div>
      {/* Prominent scoreline */}
      <div className="mb-3 grid grid-cols-[1fr_auto_1fr] items-center gap-3">
        <div className={`text-right text-sm sm:text-base ${homeWon ? "font-bold text-zinc-50" : "text-zinc-400"}`}>
          {row.home_team}
        </div>
        <div className="rounded-lg bg-zinc-800 px-4 py-1.5 text-2xl font-bold tabular-nums text-zinc-50">
          {row.home_goals}<span className="mx-1 text-zinc-500">–</span>{row.away_goals}
        </div>
        <div className={`text-left text-sm sm:text-base ${awayWon ? "font-bold text-zinc-50" : "text-zinc-400"}`}>
          {row.away_team}
        </div>
      </div>
      <ProbBar row={row} />
      <div className="mt-2 text-xs text-zinc-400">{pickLabel(row)}</div>
    </div>
  );
}

/** Upcoming match: no score yet, our prediction front and center. */
function UpcomingCard({ row }: { row: Row }) {
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-2 flex items-center justify-between">
        <div className="flex items-baseline gap-2 font-medium">
          <span>{row.home_team}</span>
          <span className="text-zinc-500">vs</span>
          <span>{row.away_team}</span>
        </div>
        <span className="text-xs text-zinc-500">{row.match_date}</span>
      </div>
      <ProbBar row={row} />
      <div className="mt-2 text-xs text-zinc-400">{pickLabel(row)}</div>
    </div>
  );
}

export default async function Home() {
  const { rows, kpis, buckets } = await getDashboardData();
  const beatsBaseline = kpis.meanRps < kpis.baselineRps;
  const finished = rows.filter((r) => r.status === "finished");
  const upcoming = rows
    .filter((r) => r.status !== "finished")
    .sort((a, b) => (a.match_date < b.match_date ? -1 : 1)); // soonest first

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="mx-auto max-w-5xl px-5 py-10">
        <header className="mb-8">
          <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">🏆 World Cup Oracle</h1>
          <p className="mt-2 max-w-2xl text-zinc-400">
            A hybrid match-prediction engine (Elo + Dixon-Coles goals model) for the 2026 FIFA World
            Cup. The math owns the probability; calibrated, transparent, judged honestly against every result.
          </p>
        </header>

        <section className="mb-10 grid grid-cols-2 gap-4 sm:grid-cols-4">
          <Kpi label="Matches scored" value={String(kpis.n)} sub="played so far" />
          <Kpi label="Pick accuracy" value={pct(kpis.accuracy)} sub="right outcome" />
          <Kpi
            label="RPS (quality)"
            value={kpis.meanRps.toFixed(3)}
            sub={`baseline ${kpis.baselineRps.toFixed(3)}${beatsBaseline ? " — beating it ✓" : ""}`}
          />
          <Kpi label="Brier score" value={kpis.meanBrier.toFixed(3)} sub="lower is better" />
        </section>

        {upcoming.length > 0 && (
          <section className="mb-10">
            <h2 className="mb-4 text-lg font-semibold">🔮 Upcoming predictions ({upcoming.length})</h2>
            <div className="grid gap-3 sm:grid-cols-2">
              {upcoming.map((row) => (
                <UpcomingCard key={row.match_id} row={row} />
              ))}
            </div>
          </section>
        )}

        <section className="mb-10 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
          <h2 className="mb-1 text-lg font-semibold">Accuracy by model confidence</h2>
          <p className="mb-4 text-sm text-zinc-400">
            How often the engine is right, grouped by how confident its top pick was.
          </p>
          <ConfidenceChart data={buckets} />
        </section>

        <section className="mb-10">
          <h2 className="mb-4 text-lg font-semibold">📊 Track record — played matches ({finished.length})</h2>
          <div className="space-y-3">
            {finished.map((row) => (
              <FinishedCard key={row.match_id} row={row} />
            ))}
          </div>
        </section>

        <footer className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 text-sm text-zinc-400">
          <p>
            <span className="font-medium text-zinc-300">How to read this:</span> ~50–55% accuracy is
            world-class for soccer (the bookmakers live there too). We judge the engine mainly on{" "}
            <span className="text-zinc-200">RPS</span> — the quality of its probabilities — not just
            win/lose. Upcoming predictions use a model trained on all data to date; the track record
            uses a model frozen before kickoff (no hindsight). Small sample early on — read with caution.
          </p>
        </footer>
      </div>
    </main>
  );
}
