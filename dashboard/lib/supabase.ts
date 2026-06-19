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
  status: string;
  p_home: number;
  p_draw: number;
  p_away: number;
  predicted_outcome: Outcome;
  actual_outcome: Outcome | null;
  correct: boolean | null;
  rps: number | null;
};

export type Kpis = {
  n: number;
  accuracy: number;
  meanRps: number;
  meanBrier: number;
  baselineRps: number;
};

export type Bucket = { bucket: string; accuracy: number; n: number };

export type Dashboard = { rows: Row[]; kpis: Kpis; buckets: Bucket[] };

const BASELINE_RPS = 0.1883; // uniform 0.46/0.27/0.27 baseline

export async function getDashboardData(): Promise<Dashboard> {
  const [m, p, r] = await Promise.all([
    supabase.from("wco_matches").select("*"),
    supabase.from("wco_predictions").select("*"),
    supabase.from("wco_prediction_results").select("*"),
  ]);

  const matches = (m.data ?? []) as Record<string, unknown>[];
  const preds = (p.data ?? []) as Record<string, unknown>[];
  const results = (r.data ?? []) as Record<string, unknown>[];

  const matchById = new Map(matches.map((x) => [x.match_id as string, x]));
  const resByMatch = new Map(results.map((x) => [x.match_id as string, x]));

  const rows: Row[] = preds
    .map((pr) => {
      const mm = matchById.get(pr.match_id as string) ?? {};
      const rr = resByMatch.get(pr.match_id as string) ?? {};
      return {
        match_id: pr.match_id as string,
        match_date: (mm.match_date as string) ?? "",
        home_team: (mm.home_team as string) ?? "?",
        away_team: (mm.away_team as string) ?? "?",
        home_goals: (mm.home_goals as number) ?? null,
        away_goals: (mm.away_goals as number) ?? null,
        status: (mm.status as string) ?? "scheduled",
        p_home: Number(pr.p_home),
        p_draw: Number(pr.p_draw),
        p_away: Number(pr.p_away),
        predicted_outcome: pr.predicted_outcome as Outcome,
        actual_outcome: (rr.actual_outcome as Outcome) ?? null,
        correct: (rr.correct as boolean) ?? null,
        rps: rr.rps != null ? Number(rr.rps) : null,
      };
    })
    .sort((a, b) => (a.match_date < b.match_date ? 1 : -1));

  const scored = rows.filter((x) => x.correct != null);
  const n = scored.length;
  const accuracy = n ? scored.filter((x) => x.correct).length / n : 0;
  const meanRps = n ? scored.reduce((s, x) => s + (x.rps ?? 0), 0) / n : 0;
  const meanBrier = results.length
    ? results.reduce((s, x) => s + Number((x.brier as number) ?? 0), 0) / results.length
    : 0;

  const defs: { label: string; lo: number; hi: number }[] = [
    { label: "<40%", lo: 0, hi: 0.4 },
    { label: "40-55%", lo: 0.4, hi: 0.55 },
    { label: "55-70%", lo: 0.55, hi: 0.7 },
    { label: ">70%", lo: 0.7, hi: 1.01 },
  ];
  const buckets: Bucket[] = defs.map((d) => {
    const inB = scored.filter((x) => {
      const conf = Math.max(x.p_home, x.p_draw, x.p_away);
      return conf >= d.lo && conf < d.hi;
    });
    return {
      bucket: d.label,
      n: inB.length,
      accuracy: inB.length ? inB.filter((x) => x.correct).length / inB.length : 0,
    };
  });

  return { rows, kpis: { n, accuracy, meanRps, meanBrier, baselineRps: BASELINE_RPS }, buckets };
}
