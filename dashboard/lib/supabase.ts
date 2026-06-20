import { createClient } from "@supabase/supabase-js";

const url = process.env.NEXT_PUBLIC_SUPABASE_URL!;
const key = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!;

export const supabase = createClient(url, key);

/* ─── Core types (original) ─────────────────────────────────────── */

export type Outcome = "H" | "D" | "A";

export type Row = {
  match_id: string;
  match_date: string;
  home_team: string;
  away_team: string;
  home_goals: number | null;
  away_goals: number | null;
  played: boolean;
  p_home: number;
  p_draw: number;
  p_away: number;
  predicted_outcome: Outcome;
  actual_outcome: Outcome | null;
  correct: boolean | null;
  rps: number | null;
  pred_updated_at: string | null;
  kickoff_utc: string | null;
  match_updated_at: string | null;
};

export type Kpis = {
  n: number;
  accuracy: number;
  meanRps: number;
  meanBrier: number;
  baselineRps: number;
};

export type ConfPoint = { date: string; confidence: number; accuracy: number | null; n: number };

export type Dashboard = { rows: Row[]; kpis: Kpis; series: ConfPoint[] };

/* ─── Extended types ─────────────────────────────────────────────── */

export type WcoMatch = {
  match_id: string;
  stage: string;
  group_letter: string | null;
  match_date: string | null;
  kickoff_utc: string | null;
  home_team: string;
  away_team: string;
  status: "scheduled" | "finished";
  home_goals: number | null;
  away_goals: number | null;
  neutral: boolean | null;
  updated_at: string | null;
};

export type WcoPrediction = {
  match_id: string;
  model_version: string;
  run_date: string;
  p_home: number;
  p_draw: number;
  p_away: number;
  predicted_outcome: Outcome;
  updated_at: string | null;
};

export type PlayerStat = {
  name: string;
  pos: string;
  starter: boolean;
  jersey: number | null;
  stats: {
    saves?: number;
    shotsOnTarget?: number;
    goalAssists?: number;
    yellowCards?: number;
    redCards?: number;
    foulsCommitted?: number;
  };
};

export type Scorer = {
  team: "home" | "away";
  player: string;
  minute: string | number;
};

export type MatchDetailPayload = {
  lineups?: {
    home: PlayerStat[];
    away: PlayerStat[];
  };
  scorers?: Scorer[];
};

export type WcoMatchDetail = {
  match_id: string;
  kind: "actual" | "projected";
  ht_home: number | null;
  ht_away: number | null;
  ft_home: number | null;
  ft_away: number | null;
  formation_home: string | null;
  formation_away: string | null;
  payload: MatchDetailPayload | null;
  updated_at: string | null;
};

export type WcoSimTeam = {
  team: string;
  run_date: string;
  group_letter: string | null;
  p_group_advance: number;
  p_win_group: number;
  p_reach_r16: number;
  p_reach_qf: number;
  p_reach_sf: number;
  p_reach_final: number;
  p_win_title: number;
};

export type WcoEloHistory = {
  team: string;
  match_date: string;
  rating: number;
};

export type WcoFeature = {
  match_id: string;
  feature_set: string;
  payload: { top?: [number, number, number][] } | null;
};

/* ─── Helpers ────────────────────────────────────────────────────── */

const BASELINE_RPS = 0.1883;

function outcomeFromGoals(h: number, a: number): Outcome {
  return h > a ? "H" : h < a ? "A" : "D";
}
function oneHot(o: Outcome): [number, number, number] {
  return o === "H" ? [1, 0, 0] : o === "D" ? [0, 1, 0] : [0, 0, 1];
}
function rpsCalc(p: [number, number, number], actual: Outcome): number {
  const e = oneHot(actual);
  let cp = 0, ce = 0, t = 0;
  for (let i = 0; i < 2; i++) { cp += p[i]; ce += e[i]; t += (cp - ce) ** 2; }
  return t / 2;
}
function brierCalc(p: [number, number, number], actual: Outcome): number {
  const e = oneHot(actual);
  return (p[0] - e[0]) ** 2 + (p[1] - e[1]) ** 2 + (p[2] - e[2]) ** 2;
}

/* ─── Original getDashboardData (unchanged) ──────────────────────── */

export async function getDashboardData(): Promise<Dashboard> {
  const [m, p] = await Promise.all([
    supabase.from("wco_matches").select("*"),
    supabase.from("wco_predictions").select("*"),
  ]);

  const matches = (m.data ?? []) as Record<string, unknown>[];
  const preds = (p.data ?? []) as Record<string, unknown>[];

  const matchById = new Map(matches.map((x) => [x.match_id as string, x]));

  const predsByMatch = new Map<string, Record<string, unknown>[]>();
  for (const pr of preds) {
    const mid = pr.match_id as string;
    (predsByMatch.get(mid) ?? predsByMatch.set(mid, []).get(mid)!).push(pr);
  }

  const rows: Row[] = [];
  for (const [mid, plist] of predsByMatch) {
    const mm = matchById.get(mid);
    if (!mm) continue;
    const pick = [...plist].sort((a, b) => (String(a.run_date) < String(b.run_date) ? 1 : -1))[0];
    const hg = mm.home_goals as number | null;
    const ag = mm.away_goals as number | null;
    const played = hg != null && ag != null;
    const probs: [number, number, number] = [Number(pick.p_home), Number(pick.p_draw), Number(pick.p_away)];
    const predicted = pick.predicted_outcome as Outcome;
    const actual = played ? outcomeFromGoals(hg!, ag!) : null;
    rows.push({
      match_id: mid,
      match_date: (mm.match_date as string) ?? "",
      home_team: (mm.home_team as string) ?? "?",
      away_team: (mm.away_team as string) ?? "?",
      home_goals: hg,
      away_goals: ag,
      played,
      p_home: probs[0],
      p_draw: probs[1],
      p_away: probs[2],
      predicted_outcome: predicted,
      actual_outcome: actual,
      correct: actual ? predicted === actual : null,
      rps: actual ? rpsCalc(probs, actual) : null,
      pred_updated_at: (pick.updated_at as string) ?? null,
      kickoff_utc: (mm.kickoff_utc as string) ?? null,
      match_updated_at: (mm.updated_at as string) ?? null,
    });
  }

  const scored = rows.filter((x) => x.played && x.actual_outcome);
  const n = scored.length;
  const accuracy = n ? scored.filter((x) => x.correct).length / n : 0;
  const meanRps = n ? scored.reduce((s, x) => s + (x.rps ?? 0), 0) / n : 0;
  const meanBrier = n
    ? scored.reduce((s, x) => s + brierCalc([x.p_home, x.p_draw, x.p_away], x.actual_outcome!), 0) / n
    : 0;

  const byDate = new Map<string, Row[]>();
  for (const row of rows) {
    if (!row.match_date) continue;
    (byDate.get(row.match_date) ?? byDate.set(row.match_date, []).get(row.match_date)!).push(row);
  }
  const series: ConfPoint[] = [...byDate.entries()]
    .sort((a, b) => (a[0] < b[0] ? -1 : 1))
    .map(([date, rs]) => {
      const conf = rs.reduce((s, x) => s + Math.max(x.p_home, x.p_draw, x.p_away), 0) / rs.length;
      const fin = rs.filter((x) => x.correct != null);
      const acc = fin.length ? fin.filter((x) => x.correct).length / fin.length : null;
      return { date, confidence: conf, accuracy: acc, n: rs.length };
    });

  return { rows, kpis: { n, accuracy, meanRps, meanBrier, baselineRps: BASELINE_RPS }, series };
}

/* ─── New fetchers ───────────────────────────────────────────────── */

export async function getAllMatches(): Promise<WcoMatch[]> {
  const { data } = await supabase
    .from("wco_matches")
    .select("*")
    .order("kickoff_utc", { ascending: true });
  return (data ?? []) as WcoMatch[];
}

export async function getAllPredictions(): Promise<WcoPrediction[]> {
  const { data } = await supabase.from("wco_predictions").select("*");
  return (data ?? []) as WcoPrediction[];
}

/** Earlier pipeline versions wrote jsonb columns double-encoded (as JSON
 *  strings). Tolerate both string and object payloads so the UI always works. */
function parsePayload(p: unknown): unknown {
  if (typeof p === "string") {
    try { return JSON.parse(p); } catch { return null; }
  }
  return p ?? null;
}

export async function getAllMatchDetails(): Promise<WcoMatchDetail[]> {
  const { data } = await supabase.from("wco_match_detail").select("*");
  return (data ?? []).map((d) => ({
    ...(d as Record<string, unknown>),
    payload: parsePayload((d as Record<string, unknown>).payload),
  })) as WcoMatchDetail[];
}

export async function getSimTeams(): Promise<WcoSimTeam[]> {
  const { data } = await supabase
    .from("wco_sim_team")
    .select("*")
    .order("p_win_title", { ascending: false });
  return (data ?? []) as WcoSimTeam[];
}

export async function getEloHistory(): Promise<WcoEloHistory[]> {
  const { data } = await supabase
    .from("wco_elo_history")
    .select("*")
    .order("match_date", { ascending: true });
  return (data ?? []) as WcoEloHistory[];
}

export async function getFeatures(): Promise<WcoFeature[]> {
  const { data } = await supabase
    .from("wco_features")
    .select("*")
    .eq("feature_set", "scoreline_v1");
  return (data ?? []).map((f) => ({
    ...(f as Record<string, unknown>),
    payload: parsePayload((f as Record<string, unknown>).payload),
  })) as WcoFeature[];
}

/* ─── Scoreline helpers ──────────────────────────────────────────── */

/** Map match_id → top scoreline array for O(1) per-row lookup. */
export function buildScorelineMap(
  features: WcoFeature[]
): Map<string, [number, number, number][]> {
  const map = new Map<string, [number, number, number][]>();
  for (const f of features) {
    const top = f.payload?.top;
    if (top && top.length > 0) map.set(f.match_id, top);
  }
  return map;
}

/**
 * Derive a single "predicted score" from the scoreline distribution.
 *
 * Strategy: return the HIGHEST-probability scoreline whose W/D/L outcome
 * matches `predictedOutcome`. This avoids Dixon-Coles quirks where the
 * single most-likely exact score contradicts the model's W/D/L pick.
 *
 * Falls back to top[0] when no scoreline in the list matches the predicted
 * outcome. Returns null when the list is empty/null.
 */
export function predictedScore(
  featureTop: [number, number, number][] | null | undefined,
  predictedOutcome: Outcome
): { home: number; away: number; prob: number } | null {
  if (!featureTop || featureTop.length === 0) return null;

  function scoreOutcome(h: number, a: number): Outcome {
    return h > a ? "H" : h < a ? "A" : "D";
  }

  // highest-prob entry matching the predicted outcome (list is already sorted desc by prob)
  const match = featureTop.find(([h, a]) => scoreOutcome(h, a) === predictedOutcome);
  const entry = match ?? featureTop[0];
  return { home: entry[0], away: entry[1], prob: entry[2] };
}

/* ─── Computation helpers ────────────────────────────────────────── */

export type EnrichedMatch = WcoMatch & {
  prediction: WcoPrediction | null;
  actual_outcome: Outcome | null;
  correct: boolean | null;
};

export function enrichMatches(
  matches: WcoMatch[],
  predictions: WcoPrediction[]
): EnrichedMatch[] {
  const predMap = new Map<string, WcoPrediction>();
  for (const p of predictions) {
    const existing = predMap.get(p.match_id);
    if (!existing || p.run_date > existing.run_date) {
      predMap.set(p.match_id, p);
    }
  }

  return matches.map((m) => {
    const pred = predMap.get(m.match_id) ?? null;
    const hg = m.home_goals;
    const ag = m.away_goals;
    const played = hg != null && ag != null;
    const actual_outcome = played ? outcomeFromGoals(hg!, ag!) : null;
    const correct =
      actual_outcome != null && pred != null
        ? pred.predicted_outcome === actual_outcome
        : null;
    return { ...m, prediction: pred, actual_outcome, correct };
  });
}

export const STAGE_ORDER: Record<string, number> = {
  "Group A": 0, "Group B": 1, "Group C": 2, "Group D": 3,
  "Group E": 4, "Group F": 5, "Group G": 6, "Group H": 7,
  "Group I": 8, "Group J": 9, "Group K": 10, "Group L": 11,
  "Round of 32": 12, "Round of 16": 13,
  "Quarter-final": 14, "Semi-final": 15,
  "Third place": 16, "Final": 17,
};

export function stageOrder(stage: string): number {
  return STAGE_ORDER[stage] ?? 99;
}

export type CalibrationPoint = {
  bin: string;
  predicted: number;
  observed: number;
  n: number;
};

export function computeCalibration(enriched: EnrichedMatch[]): CalibrationPoint[] {
  const finished = enriched.filter((m) => m.actual_outcome && m.prediction);
  if (finished.length === 0) return [];

  const bins = 10;
  const buckets: { sum: number; hits: number; n: number }[] = Array.from(
    { length: bins },
    () => ({ sum: 0, hits: 0, n: 0 })
  );

  for (const m of finished) {
    const p = m.prediction!;
    const ao = m.actual_outcome!;
    const predicted = ao === "H" ? p.p_home : ao === "D" ? p.p_draw : p.p_away;
    const idx = Math.min(Math.floor(predicted * bins), bins - 1);
    buckets[idx].sum += predicted;
    buckets[idx].hits += 1;
    buckets[idx].n += 1;
  }

  return buckets
    .map((b, i) => ({
      bin: `${i * 10}–${(i + 1) * 10}%`,
      predicted: b.n > 0 ? Math.round((b.sum / b.n) * 100) : i * 10 + 5,
      observed: b.n > 0 ? Math.round((b.hits / b.n) * 100) : 0,
      n: b.n,
    }))
    .filter((b) => b.n > 0);
}

export type StandingRow = {
  team: string;
  played: number;
  w: number;
  d: number;
  l: number;
  gf: number;
  ga: number;
  gd: number;
  pts: number;
  p_advance: number | null;
};

export function computeGroupStandings(
  matches: WcoMatch[],
  simTeams: WcoSimTeam[]
): Map<string, StandingRow[]> {
  const simMap = new Map<string, WcoSimTeam>();
  for (const s of simTeams) simMap.set(s.team, s);

  const finished = matches.filter((m) => m.group_letter && m.status === "finished");

  const teamStats = new Map<string, StandingRow>();
  const getTeam = (name: string, group: string): StandingRow => {
    const key = `${group}:${name}`;
    if (!teamStats.has(key)) {
      const sim = simMap.get(name);
      teamStats.set(key, {
        team: name,
        played: 0, w: 0, d: 0, l: 0,
        gf: 0, ga: 0, gd: 0, pts: 0,
        p_advance: sim ? sim.p_group_advance : null,
      });
    }
    return teamStats.get(key)!;
  };

  for (const m of finished) {
    if (m.home_goals == null || m.away_goals == null) continue;
    const g = m.group_letter!;
    const home = getTeam(m.home_team, g);
    const away = getTeam(m.away_team, g);
    const hg = m.home_goals;
    const ag = m.away_goals;

    home.played++; away.played++;
    home.gf += hg; home.ga += ag;
    away.gf += ag; away.ga += hg;
    home.gd = home.gf - home.ga;
    away.gd = away.gf - away.ga;

    if (hg > ag) { home.w++; home.pts += 3; away.l++; }
    else if (hg < ag) { away.w++; away.pts += 3; home.l++; }
    else { home.d++; home.pts++; away.d++; away.pts++; }
  }

  // Also include scheduled matches' teams so groups show up even before play
  const allGroupMatches = matches.filter((m) => m.group_letter);
  for (const m of allGroupMatches) {
    const g = m.group_letter!;
    getTeam(m.home_team, g);
    getTeam(m.away_team, g);
  }

  const groups = new Map<string, StandingRow[]>();
  for (const [key, row] of teamStats) {
    const group = key.split(":")[0];
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group)!.push(row);
  }

  for (const [, rows] of groups) {
    rows.sort((a, b) => b.pts - a.pts || b.gd - a.gd || b.gf - a.gf);
  }

  return groups;
}

export type UpsetMatch = EnrichedMatch & {
  winner_prob: number;
  winner: string;
};

export function findUpsets(enriched: EnrichedMatch[]): UpsetMatch[] {
  return enriched
    .filter((m) => m.actual_outcome && m.prediction && m.home_goals != null)
    .flatMap((m): UpsetMatch[] => {
      const ao = m.actual_outcome!;
      const p = m.prediction!;
      const winnerProb =
        ao === "H" ? p.p_home : ao === "D" ? p.p_draw : p.p_away;
      const winner =
        ao === "H" ? m.home_team : ao === "A" ? m.away_team : "Draw";
      if (winnerProb < 0.25) {
        return [{ ...m, winner_prob: winnerProb, winner }];
      }
      return [];
    })
    .sort((a, b) => a.winner_prob - b.winner_prob);
}
