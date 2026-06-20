"use client";

import { useCallback, useMemo, useState, useTransition } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import type {
  EnrichedMatch,
  WcoFeature,
  WcoMatchDetail,
  WcoSimTeam,
  WcoEloHistory,
  WcoMatch,
  CalibrationPoint,
  StandingRow,
  UpsetMatch,
} from "@/lib/supabase";
import { stageOrder, buildScorelineMap, predictedScore } from "@/lib/supabase";
import { MatchDetailPanel } from "@/components/MatchDetail";
import { SimTable } from "@/components/SimTable";
import { GroupStandings } from "@/components/GroupStandings";
import { CalibrationChart } from "@/components/CalibrationChart";
import { EloChart } from "@/components/EloChart";
import { UpsetList } from "@/components/UpsetList";
import { ConfidenceTrend } from "@/components/ConfidenceChart";
import type { ConfPoint, Kpis } from "@/lib/supabase";

/* ─── helpers ─────────────────────────────────────────────────── */

const pct = (x: number) => `${Math.round(x * 100)}%`;

const OUTCOME_LABEL: Record<string, string> = { H: "Home", D: "Draw", A: "Away" };

function fmtKickoff(iso: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(d.getUTCMonth() + 1)}/${p(d.getUTCDate())} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} UTC`;
}

function fmtDate(s: string | null): string {
  if (!s) return "—";
  const d = new Date(s);
  if (isNaN(d.getTime())) return s;
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
}

/* ─── Mini prob bar ────────────────────────────────────────────── */

function MiniProbBar({ ph, pd, pa, pick }: { ph: number; pd: number; pa: number; pick: string }) {
  const segs = [
    { k: "H", w: ph, c: "bg-emerald-600" },
    { k: "D", w: pd, c: "bg-zinc-600" },
    { k: "A", w: pa, c: "bg-sky-600" },
  ];
  return (
    <div className="flex h-5 w-full max-w-[160px] overflow-hidden rounded text-[9px] font-semibold text-white/90">
      {segs.map((s) => (
        <div
          key={s.k}
          className={`${s.c} flex items-center justify-center ${pick === s.k ? "ring-1 ring-inset ring-white/70" : ""}`}
          style={{ width: `${Math.max(s.w * 100, 5)}%` }}
          title={`${OUTCOME_LABEL[s.k]}: ${pct(s.w)}`}
        >
          {s.w > 0.18 ? pct(s.w) : ""}
        </div>
      ))}
    </div>
  );
}

/* ─── Filter / search bar ──────────────────────────────────────── */

type FilterState = {
  query: string;
  stage: string;
  status: "all" | "played" | "upcoming";
};

function FilterBar({
  filters,
  onChange,
  stages,
}: {
  filters: FilterState;
  onChange: (f: FilterState) => void;
  stages: string[];
}) {
  return (
    <div className="mb-4 flex flex-wrap gap-2">
      <input
        type="search"
        placeholder="Search team…"
        value={filters.query}
        onChange={(e) => onChange({ ...filters, query: e.target.value })}
        className="h-8 rounded-lg border border-zinc-700 bg-zinc-900 px-3 text-sm text-zinc-200 placeholder-zinc-500 focus:border-emerald-500 focus:outline-none"
      />
      <select
        value={filters.stage}
        onChange={(e) => onChange({ ...filters, stage: e.target.value })}
        className="h-8 rounded-lg border border-zinc-700 bg-zinc-900 px-2 text-sm text-zinc-200 focus:border-emerald-500 focus:outline-none"
      >
        <option value="">All stages</option>
        {stages.map((s) => (
          <option key={s} value={s}>{s}</option>
        ))}
      </select>
      <select
        value={filters.status}
        onChange={(e) => onChange({ ...filters, status: e.target.value as FilterState["status"] })}
        className="h-8 rounded-lg border border-zinc-700 bg-zinc-900 px-2 text-sm text-zinc-200 focus:border-emerald-500 focus:outline-none"
      >
        <option value="all">All</option>
        <option value="played">Played</option>
        <option value="upcoming">Upcoming</option>
      </select>
      {(filters.query || filters.stage || filters.status !== "all") && (
        <button
          onClick={() => onChange({ query: "", stage: "", status: "all" })}
          className="h-8 rounded-lg border border-zinc-700 bg-zinc-800 px-3 text-sm text-zinc-400 hover:text-zinc-200"
        >
          Clear
        </button>
      )}
    </div>
  );
}

/* ─── Single match row ─────────────────────────────────────────── */

function MatchRow({
  match,
  selected,
  onClick,
  scorelineTop,
}: {
  match: EnrichedMatch;
  selected: boolean;
  onClick: () => void;
  scorelineTop?: [number, number, number][] | null;
}) {
  const pred = match.prediction;
  const hasScore = match.home_goals != null && match.away_goals != null;

  const ps = pred
    ? predictedScore(scorelineTop, pred.predicted_outcome)
    : null;

  return (
    <button
      onClick={onClick}
      className={`group w-full rounded-xl border px-4 py-3 text-left transition-colors ${
        selected
          ? "border-emerald-500/60 bg-emerald-950/30"
          : "border-zinc-800 bg-zinc-900/40 hover:border-zinc-700 hover:bg-zinc-900/70"
      }`}
    >
      <div className="flex items-center gap-3">
        {/* Date / time */}
        <div className="w-[90px] shrink-0 text-xs text-zinc-500">
          {fmtDate(match.match_date ?? match.kickoff_utc)}
        </div>

        {/* Teams */}
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5 text-sm font-medium text-zinc-100">
            <span className="truncate">{match.home_team}</span>
            <span className="text-zinc-500">vs</span>
            <span className="truncate">{match.away_team}</span>
          </div>
          {/* Predicted score chip */}
          {ps && (
            <div className="mt-0.5 flex items-center gap-1.5">
              <span className="text-[10px] text-zinc-500">Pred</span>
              <span className="font-mono text-[11px] font-semibold text-emerald-400">
                {ps.home}–{ps.away}
              </span>
              {hasScore && (
                <>
                  <span className="text-[10px] text-zinc-600">· Actual</span>
                  <span className="font-mono text-[11px] font-semibold text-zinc-300">
                    {match.home_goals}–{match.away_goals}
                  </span>
                </>
              )}
            </div>
          )}
        </div>

        {/* Prediction bar */}
        {pred ? (
          <div className="shrink-0">
            <MiniProbBar
              ph={pred.p_home}
              pd={pred.p_draw}
              pa={pred.p_away}
              pick={pred.predicted_outcome}
            />
          </div>
        ) : (
          <div className="w-[160px] shrink-0 text-right text-xs text-zinc-600">no prediction</div>
        )}

        {/* Score / time */}
        <div className="w-[80px] shrink-0 text-right text-sm">
          {hasScore ? (
            <span className="font-mono font-bold text-zinc-100">
              {match.home_goals}–{match.away_goals}
              {match.correct != null && (
                <span className={`ml-1.5 text-xs ${match.correct ? "text-emerald-400" : "text-rose-400"}`}>
                  {match.correct ? "✓" : "✗"}
                </span>
              )}
            </span>
          ) : (
            <span className="text-xs text-zinc-500">{fmtKickoff(match.kickoff_utc)}</span>
          )}
        </div>

        {/* Arrow */}
        <div className={`shrink-0 text-zinc-600 transition-colors ${selected ? "text-emerald-400" : "group-hover:text-zinc-400"}`}>›</div>
      </div>
    </button>
  );
}

/* ─── Stage group ──────────────────────────────────────────────── */

function StageGroup({
  stage,
  matches,
  selectedId,
  onSelect,
  scorelineMap,
}: {
  stage: string;
  matches: EnrichedMatch[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  scorelineMap: Map<string, [number, number, number][]>;
}) {
  const [expanded, setExpanded] = useState(true);
  return (
    <div className="mb-4">
      <button
        onClick={() => setExpanded((e) => !e)}
        className="mb-2 flex w-full items-center gap-2 text-left"
      >
        <span className="text-xs font-semibold uppercase tracking-widest text-zinc-400">{stage}</span>
        <span className="text-xs text-zinc-600">({matches.length})</span>
        <span className="ml-auto text-zinc-600">{expanded ? "▲" : "▼"}</span>
      </button>
      {expanded && (
        <div className="space-y-1.5">
          {matches.map((m) => (
            <MatchRow
              key={m.match_id}
              match={m}
              selected={selectedId === m.match_id}
              onClick={() => onSelect(m.match_id)}
              scorelineTop={scorelineMap.get(m.match_id)}
            />
          ))}
        </div>
      )}
    </div>
  );
}

/* ─── Tab bar ──────────────────────────────────────────────────── */

type OverviewTab = "odds" | "groups" | "calibration" | "elo" | "upsets" | "confidence";

const TABS: { id: OverviewTab; label: string }[] = [
  { id: "odds", label: "Title Odds" },
  { id: "groups", label: "Group Standings" },
  { id: "calibration", label: "Calibration" },
  { id: "elo", label: "Elo Trends" },
  { id: "upsets", label: "Upsets" },
  { id: "confidence", label: "Confidence" },
];

function TabBar({ active, onChange }: { active: OverviewTab; onChange: (t: OverviewTab) => void }) {
  return (
    <div className="mb-6 flex flex-wrap gap-1 border-b border-zinc-800 pb-px">
      {TABS.map((t) => (
        <button
          key={t.id}
          onClick={() => onChange(t.id)}
          className={`rounded-t px-3 py-1.5 text-sm transition-colors ${
            active === t.id
              ? "border-b-2 border-emerald-500 text-emerald-400"
              : "text-zinc-500 hover:text-zinc-300"
          }`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

/* ─── KPI strip ────────────────────────────────────────────────── */

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
      <div className="text-xs uppercase tracking-wider text-zinc-500">{label}</div>
      <div className="mt-1 text-3xl font-semibold text-zinc-50">{value}</div>
      {sub && <div className="mt-1 text-xs text-zinc-400">{sub}</div>}
    </div>
  );
}

/* ─── Main component ───────────────────────────────────────────── */

export type MatchExplorerProps = {
  enriched: EnrichedMatch[];
  details: WcoMatchDetail[];
  simTeams: WcoSimTeam[];
  eloHistory: WcoEloHistory[];
  features: WcoFeature[];
  allMatches: WcoMatch[];
  calibration: CalibrationPoint[];
  upsets: UpsetMatch[];
  groupStandings: [string, StandingRow[]][];
  kpis: Kpis;
  confSeries: ConfPoint[];
  initialMatchId: string | null;
};

export function MatchExplorer({
  enriched,
  details,
  simTeams,
  eloHistory,
  features,
  calibration,
  upsets,
  groupStandings,
  kpis,
  confSeries,
  initialMatchId,
}: MatchExplorerProps) {
  const router = useRouter();
  const searchParams = useSearchParams();
  const [, startTransition] = useTransition();

  const [selectedId, setSelectedId] = useState<string | null>(initialMatchId);
  const [filters, setFilters] = useState<FilterState>({ query: "", stage: "", status: "all" });
  const [activeTab, setActiveTab] = useState<OverviewTab>("odds");

  const handleSelect = useCallback(
    (id: string) => {
      const next = selectedId === id ? null : id;
      setSelectedId(next);
      startTransition(() => {
        const params = new URLSearchParams(searchParams.toString());
        if (next) params.set("match", next);
        else params.delete("match");
        router.replace(`?${params.toString()}`, { scroll: false });
      });
    },
    [selectedId, router, searchParams]
  );

  const handleClear = useCallback(() => {
    setSelectedId(null);
    startTransition(() => {
      const params = new URLSearchParams(searchParams.toString());
      params.delete("match");
      router.replace(`?${params.toString()}`, { scroll: false });
    });
  }, [router, searchParams]);

  // Scoreline map for fast per-row lookup
  const scorelineMap = useMemo(() => buildScorelineMap(features), [features]);

  // All unique stages in order
  const stages = useMemo(() => {
    const s = new Set(enriched.map((m) => m.stage));
    return [...s].sort((a, b) => stageOrder(a) - stageOrder(b));
  }, [enriched]);

  // Filtered matches
  const filtered = useMemo(() => {
    return enriched.filter((m) => {
      if (filters.query) {
        const q = filters.query.toLowerCase();
        if (
          !m.home_team.toLowerCase().includes(q) &&
          !m.away_team.toLowerCase().includes(q)
        )
          return false;
      }
      if (filters.stage && m.stage !== filters.stage) return false;
      if (filters.status === "played" && m.status !== "finished") return false;
      if (filters.status === "upcoming" && m.status !== "scheduled") return false;
      return true;
    });
  }, [enriched, filters]);

  // Group by stage, sorted
  const byStage = useMemo(() => {
    const map = new Map<string, EnrichedMatch[]>();
    for (const m of filtered) {
      if (!map.has(m.stage)) map.set(m.stage, []);
      map.get(m.stage)!.push(m);
    }
    return [...map.entries()].sort((a, b) => stageOrder(a[0]) - stageOrder(b[0]));
  }, [filtered]);

  const beatsBaseline = kpis.meanRps < kpis.baselineRps;

  // Selected match data
  const selectedMatch = selectedId
    ? enriched.find((m) => m.match_id === selectedId) ?? null
    : null;
  const selectedDetail = selectedId
    ? details.find((d) => d.match_id === selectedId) ?? null
    : null;
  const selectedFeature = selectedId
    ? features.find((f) => f.match_id === selectedId) ?? null
    : null;

  return (
    <div>
      {/* KPI strip — always visible */}
      <section className="mb-8 grid grid-cols-2 gap-4 sm:grid-cols-4">
        <Kpi label="Matches scored" value={String(kpis.n)} sub="played so far" />
        <Kpi label="Pick accuracy" value={pct(kpis.accuracy)} sub="right outcome" />
        <Kpi
          label="RPS (quality)"
          value={kpis.meanRps.toFixed(3)}
          sub={`baseline ${kpis.baselineRps.toFixed(3)}${beatsBaseline ? " — beating it" : ""}`}
        />
        <Kpi label="Brier score" value={kpis.meanBrier.toFixed(3)} sub="lower is better" />
      </section>

      {selectedMatch ? (
        /* ─── Detail view ─── */
        <section>
          <button
            onClick={handleClear}
            className="mb-4 flex items-center gap-1.5 text-sm text-zinc-400 hover:text-zinc-100"
          >
            ← All matches
          </button>
          <MatchDetailPanel
            match={selectedMatch}
            detail={selectedDetail}
            feature={selectedFeature}
          />
        </section>
      ) : (
        /* ─── Overview ─── */
        <>
          {/* Match table */}
          <section className="mb-10">
            <div className="mb-3 flex items-baseline justify-between">
              <h2 className="text-lg font-semibold text-zinc-100">All Matches</h2>
              <span className="text-xs text-zinc-500">
                {enriched.filter((m) => m.status === "finished").length} played ·{" "}
                {enriched.filter((m) => m.status === "scheduled").length} upcoming
              </span>
            </div>
            <FilterBar filters={filters} onChange={setFilters} stages={stages} />
            {byStage.length === 0 ? (
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-8 text-center text-zinc-500">
                No matches found.
              </div>
            ) : (
              byStage.map(([stage, matches]) => (
                <StageGroup
                  key={stage}
                  stage={stage}
                  matches={matches}
                  selectedId={selectedId}
                  onSelect={handleSelect}
                  scorelineMap={scorelineMap}
                />
              ))
            )}
          </section>

          {/* Analytics tabs */}
          <section>
            <h2 className="mb-4 text-lg font-semibold text-zinc-100">Analytics</h2>
            <TabBar active={activeTab} onChange={setActiveTab} />
            {activeTab === "odds" && (
              <SimTable teams={simTeams} />
            )}
            {activeTab === "groups" && (
              <GroupStandings standings={groupStandings} />
            )}
            {activeTab === "calibration" && (
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                <h3 className="mb-1 text-base font-semibold text-zinc-100">Calibration plot</h3>
                <p className="mb-4 text-sm text-zinc-400">
                  Predicted probability of the correct outcome vs. how often it actually happened (by decile). A well-calibrated model hugs the diagonal.
                </p>
                <CalibrationChart data={calibration} />
              </div>
            )}
            {activeTab === "elo" && (
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                <h3 className="mb-1 text-base font-semibold text-zinc-100">Elo rating trends</h3>
                <p className="mb-4 text-sm text-zinc-400">
                  Rating over match dates for selectable teams.
                </p>
                <EloChart history={eloHistory} />
              </div>
            )}
            {activeTab === "upsets" && (
              <UpsetList upsets={upsets} />
            )}
            {activeTab === "confidence" && (
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5">
                <h3 className="mb-1 text-base font-semibold text-zinc-100">Model confidence over time</h3>
                <p className="mb-4 text-sm text-zinc-400">
                  Green = avg model confidence per matchday. Blue (dashed) = actual accuracy that day.
                </p>
                <ConfidenceTrend data={confSeries} />
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
