import { createClient } from "@supabase/supabase-js";

const url = process.env.NEXT_PUBLIC_SUPABASE_URL!;
const key = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!;

export const supabase = createClient(url, key);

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
  pred_updated_at: string | null; // when the prediction was last (re)computed
  kickoff_utc: string | null;     // scheduled kickoff (upcoming matches)
  match_updated_at: string | null; // when match data was last synced/extracted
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

export async function getDashboardData(): Promise<Dashboard> {
  const [m, p] = await Promise.all([
    supabase.from("wco_matches").select("*"),
    supabase.from("wco_predictions").select("*"),
  ]);

  const matches = (m.data ?? []) as Record<string, unknown>[];
  const preds = (p.data ?? []) as Record<string, unknown>[];

  const matchById = new Map(matches.map((x) => [x.match_id as string, x]));

  // One row per match = the forecast we committed to (most recent run_date), kept
  // visible next to the actual result. We do NOT drop/merge anything.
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
