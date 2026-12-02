"use client";

import React, { useEffect, useState } from "react";
import AppShell from "@/components/AppShell";
import { apiFetch } from "@/lib/api";

interface StandingRow {
  rank: number;
  rank_label: string;
  id: string;
  short_name: string;
  full_name: string;
  division: string;
  points: number;
  gap_to_p1: number;
  restorations_count: number;
  rerack_rate: number;
  streak_days: number;
  rank_delta: string;
}

const DEFAULT_PODIUM: StandingRow[] = [
  { rank: 1, rank_label: "#01", id: "MEM-1084", short_name: "Alex M.", full_name: "Alex Miller", division: "Division Alpha • 100% Verified", points: 120, gap_to_p1: 0, restorations_count: 24, rerack_rate: 99.4, streak_days: 12, rank_delta: "P1 PACE" },
  { rank: 2, rank_label: "#02", id: "MEM-0942", short_name: "Jordan K.", full_name: "Jordan Keller", division: "Division Alpha • 100% Verified", points: 105, gap_to_p1: -15, restorations_count: 21, rerack_rate: 95.5, streak_days: 7, rank_delta: "▲ +1 Rank" },
  { rank: 3, rank_label: "#03", id: "MEM-0412", short_name: "Taylor B.", full_name: "Taylor Brooks", division: "Division Alpha • 100% Verified", points: 95, gap_to_p1: -25, restorations_count: 19, rerack_rate: 95.0, streak_days: 5, rank_delta: "━ Steady" },
];

const DEFAULT_CONTENDERS: StandingRow[] = [
  { rank: 4, rank_label: "#04", id: "MEM-2190", short_name: "Casey D.", full_name: "Casey Dawson", division: "Division Alpha", points: 85, gap_to_p1: -35, restorations_count: 17, rerack_rate: 94.4, streak_days: 4, rank_delta: "▲ +1 Rank" },
  { rank: 5, rank_label: "#05", id: "MEM-1305", short_name: "Morgan S.", full_name: "Morgan Silva", division: "Division Alpha", points: 75, gap_to_p1: -45, restorations_count: 15, rerack_rate: 93.8, streak_days: 3, rank_delta: "━ Steady" },
  { rank: 6, rank_label: "#06", id: "MEM-1418", short_name: "Riley W.", full_name: "Riley Walsh", division: "Division Alpha", points: 65, gap_to_p1: -55, restorations_count: 13, rerack_rate: 92.9, streak_days: 3, rank_delta: "━ Steady" },
  { rank: 7, rank_label: "#07", id: "MEM-1520", short_name: "Sam T.", full_name: "Sam Turner", division: "Division Alpha", points: 60, gap_to_p1: -60, restorations_count: 12, rerack_rate: 80.0, streak_days: 1, rank_delta: "▼ -1 Rank" },
  { rank: 8, rank_label: "#08", id: "MEM-1604", short_name: "Jamie P.", full_name: "Jamie Patel", division: "Division Alpha", points: 55, gap_to_p1: -65, restorations_count: 11, rerack_rate: 91.7, streak_days: 2, rank_delta: "━ Steady" },
  { rank: 9, rank_label: "#09", id: "MEM-1711", short_name: "Dana R.", full_name: "Dana Reynolds", division: "Division Alpha", points: 50, gap_to_p1: -70, restorations_count: 10, rerack_rate: 90.9, streak_days: 2, rank_delta: "━ Steady" },
  { rank: 10, rank_label: "#10", id: "MEM-1822", short_name: "Chris L.", full_name: "Chris Lindqvist", division: "Division Alpha", points: 45, gap_to_p1: -75, restorations_count: 9, rerack_rate: 90.0, streak_days: 1, rank_delta: "━ Steady" },
];

export default function GymLedStandingsPage() {
  const [podium, setPodium] = useState<StandingRow[]>(DEFAULT_PODIUM);
  const [contenders, setContenders] = useState<StandingRow[]>(DEFAULT_CONTENDERS);
  const [fullScreenMode, setFullScreenMode] = useState(false);

  useEffect(() => {
    apiFetch<any>("/api/standings")
      .then((data) => {
        if (data?.podium?.length) setPodium(data.podium);
        if (data?.contenders?.length) setContenders(data.contenders);
      })
      .catch(() => {});
  }, []);

  const p1 = podium[0] || DEFAULT_PODIUM[0];
  const p2 = podium[1] || DEFAULT_PODIUM[1];
  const p3 = podium[2] || DEFAULT_PODIUM[2];

  const content = (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Screen 11 — Gym LED Display (Figma Nodes 29:4988 & Full Screen 29:4753) */}
      <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-[#006a63]" />
              <span className="text-xs font-extrabold uppercase tracking-widest text-[#006a63]">
                LIVE GYM STANDINGS
              </span>
              <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-[#eff4ff] text-[#003594]">
                WEEK 43 • LIVE
              </span>
            </div>
            <h1 className="text-[28px] font-extrabold text-[#0b1c30] mt-1">
              GYM STANDINGS — ALL RACK PERFORMANCE FACILITY
            </h1>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <div className="text-right">
            <span className="block text-[10px] font-bold uppercase text-[#64748b]">
              ACTIVE CYCLE
            </span>
            <span className="text-sm font-extrabold text-[#006a63]">
              STAGE 04 • 14:25:58 UTC
            </span>
          </div>

          <button
            onClick={() => setFullScreenMode(!fullScreenMode)}
            className="px-4 py-2 rounded-lg bg-[#0b1c30] text-white text-xs font-bold hover:bg-[#004ac6] transition-colors"
          >
            {fullScreenMode
              ? "Exit Full Screen LED (29:4988)"
              : "Full Screen Facility LED Mode (29:4753)"}
          </button>
        </div>
      </div>

      {/* Podium + Contenders Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Podium (#01 Gold Leader + #02 Silver + #03 Bronze) */}
        <div className="lg:col-span-7 space-y-5">
          {/* #01 Gold Leader Card */}
          <div className="bg-white rounded-2xl p-6 border-2 border-[#ffb95f] shadow-sm relative overflow-hidden">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="px-2.5 py-0.5 rounded bg-[#ffb95f]/30 text-[#472a00] text-xs font-extrabold uppercase">
                  GOLD LEADER • RANK #01
                </span>
                <span className="px-2 py-0.5 rounded bg-[#eff4ff] text-[#003594] text-[11px] font-bold">
                  {p1.rank_delta}
                </span>
              </div>
              <span className="text-xs font-bold uppercase text-[#434655]">
                CHAMPION
              </span>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-4">
                <div className="h-16 w-16 rounded-2xl bg-[#ffb95f]/25 border border-[#ca8100] flex flex-col items-center justify-center text-[#472a00]">
                  <span className="text-[10px] font-bold">RANK</span>
                  <span className="text-2xl font-extrabold">#01</span>
                </div>
                <div>
                  <h2 className="text-4xl font-extrabold text-[#0b1c30]">
                    {p1.short_name}
                  </h2>
                  <p className="text-xs text-[#434655] mt-0.5">{p1.division}</p>
                </div>
              </div>

              <div className="text-right">
                <span className="block text-[11px] font-bold uppercase text-[#434655]">
                  TOTAL SCORE • Tournament High
                </span>
                <div className="flex items-baseline justify-end gap-1.5">
                  <span className="text-6xl font-extrabold text-[#006a63]">
                    {p1.points}
                  </span>
                  <span className="text-lg font-extrabold text-[#006a63]">
                    PTS
                  </span>
                </div>
              </div>
            </div>

            <div className="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-4">
              <div className="p-3 rounded-xl bg-[#f8f9ff]">
                <span className="text-[10px] font-bold uppercase text-[#434655]">
                  RESTORATIONS
                </span>
                <div className="text-xl font-extrabold text-[#0b1c30] mt-0.5">
                  {p1.restorations_count} Recovers
                </div>
              </div>
              <div className="p-3 rounded-xl bg-[#f8f9ff]">
                <span className="text-[10px] font-bold uppercase text-[#434655]">
                  RERACK RATE
                </span>
                <div className="text-xl font-extrabold text-[#006a63] mt-0.5">
                  {p1.rerack_rate}%
                </div>
              </div>
            </div>
          </div>

          {/* #02 Silver & #03 Bronze Podium Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {[
              {
                row: p2,
                title: "SILVER PODIUM",
                titleColor: "text-[#003594]",
                gap: "-15 PTS to P1",
              },
              {
                row: p3,
                title: "BRONZE PODIUM",
                titleColor: "text-[#824500]",
                gap: "-25 PTS to P1",
              },
            ].map(({ row, title, titleColor, gap }) => (
              <div
                key={row.id}
                className="bg-white rounded-2xl p-5 border border-slate-200 shadow-sm space-y-4"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className={`font-extrabold uppercase ${titleColor}`}>
                    {title}
                  </span>
                  <span className="text-[#434655] font-semibold">{gap}</span>
                </div>

                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-[10px] font-bold text-[#434655] uppercase">
                      RANK {row.rank_label}
                    </span>
                    <h3 className="text-2xl font-extrabold text-[#0b1c30]">
                      {row.short_name}
                    </h3>
                    <p className="text-xs text-[#434655]">
                      {row.restorations_count} Verified Restorations
                    </p>
                  </div>
                  <div className="text-right">
                    <span className="text-4xl font-extrabold text-[#006a63]">
                      {row.points}
                    </span>
                    <span className="block text-xs font-bold text-[#006a63]">
                      PTS
                    </span>
                  </div>
                </div>

                <div className="pt-3 border-t border-slate-100 flex items-center justify-between text-xs">
                  <span className="text-[#434655]">
                    Streak: {row.streak_days} Days
                  </span>
                  <span className="font-bold text-[#006a63]">
                    {row.rank_delta}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right: Contenders (Ranks 04 - 10) */}
        <div className="lg:col-span-5 bg-white rounded-2xl p-6 border border-slate-200 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between pb-3 border-b border-slate-100 text-xs font-bold uppercase tracking-wider text-[#64748b]">
              <span>
                CONTENDERS (RANKS 04 - {fullScreenMode ? "10" : "08"})
              </span>
              <span>POINTS</span>
            </div>

            <div className="divide-y divide-slate-100 mt-2">
              {contenders
                .slice(0, fullScreenMode ? 7 : 5)
                .map((c) => (
                  <div
                    key={c.id}
                    className="py-3.5 flex items-center justify-between"
                  >
                    <div className="flex items-center gap-3">
                      <span className="w-8 font-mono text-sm font-bold text-[#64748b]">
                        {c.rank_label}
                      </span>
                      <span className="text-base font-bold text-[#0b1c30]">
                        {c.short_name}
                      </span>
                    </div>
                    <div className="flex items-baseline gap-1">
                      <span className="text-base font-extrabold text-[#0b1c30]">
                        {c.points}
                      </span>
                      <span className="text-[10px] font-bold text-[#64748b]">
                        PTS
                      </span>
                    </div>
                  </div>
                ))}
            </div>
          </div>

          <div className="mt-6 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-[#434655]">
            <span>
              Scores update automatically from verified equipment restorations.
            </span>
            <span className="font-mono font-bold text-[#0b1c30]">
              FEED ID: #ALLRACK-DISP-01
            </span>
          </div>
        </div>
      </div>
    </div>
  );

  if (fullScreenMode) {
    return (
      <div className="min-h-screen bg-[#f8f9ff] p-8">{content}</div>
    );
  }

  return <AppShell>{content}</AppShell>;
}
