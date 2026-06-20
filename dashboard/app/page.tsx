import { getDashboardData, type Row } from "@/lib/supabase";
import { ConfidenceTrend } from "@/components/ConfidenceChart";

export const dynamic = "force-dynamic";

const pct = (x: number) => `${Math.round(x * 100)}%`;
const OUTCOME_LABEL: Record<string, string> = { H: "Home win", D: "Draw", A: "Away win" };

function fmtUTC(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getUTCFullYear()}-${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} UTC`;
}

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
    <div className="flex h-6 w-full overflow-hidden rounded-md text-[10px] font-medium text-white/90">
      {segs.map((s) => (
        <div
          key={s.k}
          className={`${s.c} flex items-center justify-center ${
            row.predicted_outcome === s.k ? "ring-2 ring-inset ring-white/80" : ""
          }`}
          style={{ width: `${Math.max(s.w * 100, 6)}%` }}
          title={`${OUTCOME_LABEL[s.k]}: ${pct(s.w)}`}
        >
          {s.w > 0.14 ? pct(s.w) : ""}
        </div>
      ))}
    </div>
  );
}

/** One match: our prediction (left) vs the actual result (right). */
function MatchRow({ row }: { row: Row }) {
  const p = { H: row.p_home, D: row.p_draw, A: row.p_away }[row.predicted_outcome];
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="truncate text-sm font-medium">
          {row.home_team} <span className="text-zinc-500">vs</span> {row.away_team}
        </div>
        <span className="shrink-0 text-xs text-zinc-500">{row.match_date}</span>
      </div>

      <div className="grid grid-cols-2 gap-4">
        {/* LEFT — prediction */}
        <div>
          <div className="mb-1.5 text-[10px] uppercase tracking-wider text-zinc-500">Prediction</div>
          <ProbBar row={row} />
          <div className="mt-1.5 text-xs text-zinc-300">
            {OUTCOME_LABEL[row.predicted_outcome]} <span className="text-zinc-500">({pct(p ?? 0)})</span>
          </div>
          <div className="mt-1 text-[10px] text-zinc-500">
            {row.played ? "Predicted (locked) " : "Updated "}
            {fmtUTC(row.pred_updated_at)}
          </div>
        </div>

        {/* RIGHT — actual result */}
        <div className="border-l border-zinc-800 pl-4">
          <div className="mb-1.5 text-[10px] uppercase tracking-wider text-zinc-500">Actual result</div>
          {row.played && row.actual_outcome ? (
            <>
              <div className="flex items-center gap-3">
                <span className="rounded-lg bg-zinc-800 px-3 py-1 text-xl font-bold tabular-nums text-zinc-50">
                  {row.home_goals}<span className="mx-1 text-zinc-500">–</span>{row.away_goals}
                </span>
                <div className="text-xs">
                  <div className="text-zinc-300">{OUTCOME_LABEL[row.actual_outcome]}</div>
                  {row.correct ? (
                    <span className="font-medium text-emerald-400">✓ correct</span>
                  ) : (
                    <span className="font-medium text-rose-400">✗ missed</span>
                  )}
                </div>
              </div>
              <div className="mt-1 text-[10px] text-zinc-500">Data pulled {fmtUTC(row.match_updated_at)}</div>
            </>
          ) : (
            <>
              <div className="flex h-[28px] items-center text-sm text-zinc-500">⏳ awaiting result</div>
              <div className="mt-1 text-[10px] text-zinc-500">Kickoff {fmtUTC(row.kickoff_utc)}</div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export default async function Home() {
  const { rows, kpis, series } = await getDashboardData();
  const beatsBaseline = kpis.meanRps < kpis.baselineRps;
  // Upcoming (soonest first) on top, then played results (newest first).
  const upcoming = rows.filter((r) => !r.played).sort((a, b) => (a.match_date < b.match_date ? -1 : 1));
  const played = rows.filter((r) => r.played).sort((a, b) => (a.match_date < b.match_date ? 1 : -1));
  const ordered = [...upcoming, ...played];

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100">
      <div className="mx-auto max-w-3xl px-5 py-10">
        <header className="mb-8">
          <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">🏆 World Cup Oracle</h1>
          <p className="mt-2 text-zinc-400">
            A hybrid match-prediction engine (Elo + Dixon-Coles goals model) for the 2026 FIFA World
            Cup. Each match shows our pre-kickoff prediction next to the actual result.
          </p>
        </header>

        <section className="mb-8 grid grid-cols-2 gap-4 sm:grid-cols-4">
          <Kpi label="Matches scored" value={String(kpis.n)} sub="played so far" />
          <Kpi label="Pick accuracy" value={pct(kpis.accuracy)} sub="right outcome" />
          <Kpi
            label="RPS (quality)"
            value={kpis.meanRps.toFixed(3)}
            sub={`baseline ${kpis.baselineRps.toFixed(3)}${beatsBaseline ? " — beating it ✓" : ""}`}
          />
          <Kpi label="Brier score" value={kpis.meanBrier.toFixed(3)} sub="lower is better" />
        </section>

        <section className="mb-8 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
          <h2 className="mb-1 text-lg font-semibold">Model confidence over time</h2>
          <p className="mb-4 text-sm text-zinc-400">
            Green = how confident the engine&apos;s top pick was, averaged per matchday. Blue (dashed) =
            how often it was actually right that day. Green above blue = over-confident; below =
            under-confident. Both extend as each matchday is played.
          </p>
          <ConfidenceTrend data={series} />
        </section>

        <section>
          <div className="mb-4 flex items-baseline justify-between">
            <h2 className="text-lg font-semibold">Prediction vs. actual result</h2>
            <span className="text-xs text-zinc-500">{played.length} played · {upcoming.length} upcoming</span>
          </div>
          <div className="space-y-3">
            {ordered.map((row) => (
              <MatchRow key={row.match_id} row={row} />
            ))}
          </div>
        </section>

        <footer className="mt-10 rounded-2xl border border-zinc-800 bg-zinc-900/40 p-5 text-sm text-zinc-400">
          <p>
            <span className="font-medium text-zinc-300">How to read this:</span> the left of each row is
            our prediction; the right is what actually happened (it shows{" "}
            <span className="text-zinc-200">⏳ awaiting result</span> until the match is played, then
            fills in with the score and ✓/✗ when the daily update runs). ~50–55% accuracy is world-class
            for soccer; we judge mainly on <span className="text-zinc-200">RPS</span> (probability
            quality), not just win/lose. Small sample early on — read with caution.
          </p>
        </footer>
      </div>
    </main>
  );
}
