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

function ResultBadge({ row }: { row: Row }) {
  if (row.correct == null)
    return <span className="rounded-full bg-zinc-800 px-2.5 py-0.5 text-xs text-zinc-400">upcoming</span>;
  return row.correct ? (
    <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-400">✓ hit</span>
  ) : (
    <span className="rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-400">✗ miss</span>
  );
}

export default async function Home() {
  const { rows, kpis, buckets } = await getDashboardData();
  const beatsBaseline = kpis.meanRps < kpis.baselineRps;

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="mx-auto max-w-5xl px-5 py-10">
        <header className="mb-8">
          <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">🏆 World Cup Oracle</h1>
          <p className="mt-2 max-w-2xl text-zinc-400">
            A hybrid match-prediction engine (Elo + Dixon-Coles goals model) for the 2026 FIFA World
            Cup. The math owns the probability; calibrated, transparent, and judged honestly against
            every result.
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

        <section className="mb-10 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
          <h2 className="mb-1 text-lg font-semibold">Accuracy by model confidence</h2>
          <p className="mb-4 text-sm text-zinc-400">
            How often the engine is right, grouped by how confident its top pick was.
          </p>
          <ConfidenceChart data={buckets} />
        </section>

        <section className="mb-10">
          <h2 className="mb-4 text-lg font-semibold">Track record — every match predicted</h2>
          <div className="space-y-3">
            {rows.map((row) => (
              <div key={row.match_id} className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
                <div className="mb-2 flex items-center justify-between gap-3">
                  <div className="flex items-baseline gap-2">
                    <span className="font-medium">{row.home_team}</span>
                    {row.home_goals != null ? (
                      <span className="font-mono text-zinc-300">
                        {row.home_goals}–{row.away_goals}
                      </span>
                    ) : (
                      <span className="text-zinc-500">vs</span>
                    )}
                    <span className="font-medium">{row.away_team}</span>
                  </div>
                  <div className="flex items-center gap-2 text-xs text-zinc-500">
                    <span>{row.match_date}</span>
                    <ResultBadge row={row} />
                  </div>
                </div>
                <ProbBar row={row} />
              </div>
            ))}
          </div>
        </section>

        <footer className="rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 text-sm text-zinc-400">
          <p>
            <span className="font-medium text-zinc-300">How to read this:</span> ~50–55% accuracy is
            world-class for soccer (the bookmakers live there too). We judge the engine mainly on{" "}
            <span className="text-zinc-200">RPS</span> — the quality of its probabilities — not just
            win/lose. The sample is small early in the tournament, so treat single numbers with
            caution. Predictions use a model frozen before kickoff (no hindsight).
          </p>
        </footer>
      </div>
    </main>
  );
}
