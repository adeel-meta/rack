"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import AppShell from "@/components/AppShell";
import { API_BASE, apiFetch } from "@/lib/api";

interface DailyLog {
  id: string;
  date_label: string;
  short_label: string;
  total_events: number;
  restorations: number;
  issues: number;
  inconclusive: number;
  compliance_rate: number;
  status: string;
}

const DEFAULT_LOGS: DailyLog[] = [
  { id: "LOG-1024", date_label: "Oct 24, 2024", short_label: "Oct 24", total_events: 568, restorations: 448, issues: 82, inconclusive: 38, compliance_rate: 78.9, status: "Review" },
  { id: "LOG-1023", date_label: "Oct 23, 2024", short_label: "Oct 23", total_events: 542, restorations: 422, issues: 80, inconclusive: 40, compliance_rate: 77.8, status: "Finalized" },
  { id: "LOG-1022", date_label: "Oct 22, 2024", short_label: "Oct 22", total_events: 574, restorations: 456, issues: 84, inconclusive: 34, compliance_rate: 79.4, status: "Finalized" },
  { id: "LOG-1021", date_label: "Oct 21, 2024", short_label: "Oct 21", total_events: 521, restorations: 398, issues: 86, inconclusive: 37, compliance_rate: 76.4, status: "Finalized" },
  { id: "LOG-1020", date_label: "Oct 20, 2024", short_label: "Oct 20", total_events: 559, restorations: 436, issues: 81, inconclusive: 42, compliance_rate: 78.0, status: "Finalized" },
  { id: "LOG-1019", date_label: "Oct 19, 2024", short_label: "Oct 19", total_events: 512, restorations: 388, issues: 83, inconclusive: 41, compliance_rate: 75.8, status: "Finalized" },
  { id: "LOG-1018", date_label: "Oct 18, 2024", short_label: "Oct 18", total_events: 566, restorations: 432, issues: 88, inconclusive: 46, compliance_rate: 76.3, status: "Finalized" },
];

export default function ComplianceHistoryPage() {
  const [logs, setLogs] = useState<DailyLog[]>(DEFAULT_LOGS);
  const [selectedDay, setSelectedDay] = useState<DailyLog>(DEFAULT_LOGS[0]);

  useEffect(() => {
    apiFetch<any>("/api/dashboard/history")
      .then((data) => {
        if (data?.daily_logs?.length) {
          setLogs(data.daily_logs);
          setSelectedDay(data.daily_logs[0]);
        }
      })
      .catch(() => {});
  }, []);

  const chartLogs = [...logs].reverse();

  return (
    <AppShell>
      {/* Screen 3 — History (Figma Node 29:6428) */}
      <div className="space-y-8 max-w-7xl mx-auto">
        <div>
          <h1 className="text-[28px] font-bold text-[#0b1c30]">
            Compliance History
          </h1>
          <p className="text-sm text-[#434655] mt-1">
            Review past station audit events and resolution rates
          </p>
        </div>

        {/* 4 Summary Metric Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <span className="text-xs font-bold uppercase tracking-wider text-[#737686]">
              TOTAL EVENTS
            </span>
            <div className="mt-2 text-5xl font-extrabold text-[#0b1c30]">
              3,842
            </div>
            <p className="mt-2 text-xs text-[#434655]">
              Across all monitored stations
            </p>
          </div>

          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <span className="text-xs font-bold uppercase tracking-wider text-[#006a63]">
              RESTORED
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#006a63]">
                2,980
              </span>
              <span className="text-base font-bold text-[#006a63]">77.6%</span>
            </div>
            <p className="mt-2 text-xs text-[#434655]">
              Compliant rack returns
            </p>
          </div>

          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <span className="text-xs font-bold uppercase tracking-wider text-[#ba1a1a]">
              NON-COMPLIANT
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#ba1a1a]">
                584
              </span>
              <span className="text-base font-bold text-[#ba1a1a]">15.2%</span>
            </div>
            <p className="mt-2 text-xs text-[#434655]">Abandoned bar/plates</p>
          </div>

          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <span className="text-xs font-bold uppercase tracking-wider text-[#737686]">
              INCONCLUSIVE
            </span>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#0b1c30]">
                278
              </span>
              <span className="text-base font-bold text-[#434655]">7.2%</span>
            </div>
            <p className="mt-2 text-xs text-[#434655]">
              Vision occluded / zero score
            </p>
          </div>
        </div>

        {/* Daily Activity Trend + Inspection Keyframe */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 bg-white rounded-xl p-6 border border-slate-200 shadow-sm">
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-base font-bold text-[#0b1c30]">
                Daily Activity Trend
              </h2>
              <div className="flex items-center gap-4 text-[11px] text-[#434655]">
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#006a63]" /> Restored
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#ba1a1a]" /> Non-Compliant
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#c3c6d6]" /> Inconclusive
                </span>
              </div>
            </div>

            <div className="h-52 flex items-end justify-between gap-4 pt-4 px-2 border-b border-slate-100">
              {chartLogs.map((day) => {
                const isSelected = day.id === selectedDay.id;
                const rHeight = Math.round((day.restorations / 600) * 160);
                const iHeight = Math.round((day.issues / 600) * 160);
                const incHeight = Math.round((day.inconclusive / 600) * 160);
                return (
                  <button
                    key={day.id}
                    onClick={() => setSelectedDay(day)}
                    className="flex-1 flex flex-col items-center group"
                  >
                    <div className="w-full max-w-[44px] flex flex-col-reverse rounded-t overflow-hidden">
                      <div
                        style={{ height: `${rHeight}px` }}
                        className="w-full bg-[#006a63] group-hover:opacity-90"
                      />
                      <div
                        style={{ height: `${iHeight}px` }}
                        className="w-full bg-[#ba1a1a]"
                      />
                      <div
                        style={{ height: `${incHeight}px` }}
                        className="w-full bg-[#c3c6d6]"
                      />
                    </div>
                    <span
                      className={`mt-2 text-[11px] font-semibold ${
                        isSelected ? "text-[#004ac6] font-bold" : "text-[#737686]"
                      }`}
                    >
                      {day.short_label}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between mb-3">
                <h2 className="text-base font-bold text-[#0b1c30]">
                  Inspection Keyframe
                </h2>
                <span className="text-[11px] font-bold text-[#006a63] bg-[#4edea3]/20 px-2 py-0.5 rounded">
                  99.1% Confidence
                </span>
              </div>
              <div className="rounded-lg overflow-hidden border border-slate-200 bg-[#0b1c30]">
                <img
                  src={`${API_BASE}/media/snapshots/evt_01.svg`}
                  alt="Inspection Keyframe"
                  className="w-full h-44 object-cover"
                />
              </div>
            </div>
            <div className="mt-3 flex items-center justify-between text-xs">
              <span className="font-bold text-[#0b1c30]">
                Restoration Confirmed
              </span>
              <span className="text-[#737686]">CAM-01 • Dumbbell Rack</span>
            </div>
          </div>
        </div>

        {/* Daily Logs Table + Selected Day Inspection Card */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="p-6 border-b border-slate-100 flex items-center justify-between">
              <div>
                <h2 className="text-xl font-bold text-[#0b1c30]">Daily Logs</h2>
                <p className="text-[11px] text-[#737686]">
                  Select a date to inspect
                </p>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="bg-[#f8f9ff] border-b border-slate-200 text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                    <th className="py-3 px-5">DATE</th>
                    <th className="py-3 px-5">TOTAL EVENTS</th>
                    <th className="py-3 px-5">RESTORATIONS</th>
                    <th className="py-3 px-5">ISSUES</th>
                    <th className="py-3 px-5">COMPLIANCE</th>
                    <th className="py-3 px-5">STATUS</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-xs">
                  {logs.map((log) => {
                    const active = log.id === selectedDay.id;
                    return (
                      <tr
                        key={log.id}
                        onClick={() => setSelectedDay(log)}
                        className={`cursor-pointer transition-colors ${
                          active ? "bg-[#f0f4fd]" : "hover:bg-[#f8f9ff]"
                        }`}
                      >
                        <td className="py-3.5 px-5 font-bold text-[#0b1c30]">
                          {log.date_label}
                        </td>
                        <td className="py-3.5 px-5 font-semibold text-[#0b1c30]">
                          {log.total_events}
                        </td>
                        <td className="py-3.5 px-5 font-bold text-[#006a63]">
                          {log.restorations}
                        </td>
                        <td className="py-3.5 px-5 font-bold text-[#ba1a1a]">
                          {log.issues}
                        </td>
                        <td className="py-3.5 px-5 font-bold text-[#006a63]">
                          {log.compliance_rate}%
                        </td>
                        <td className="py-3.5 px-5">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                              log.status === "Review"
                                ? "bg-[#ffb95f]/25 text-[#824500]"
                                : "bg-[#4edea3]/20 text-[#006a63]"
                            }`}
                          >
                            {log.status}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Right Day Inspection Drawer */}
          <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm flex flex-col justify-between">
            <div>
              <div className="flex items-center justify-between">
                <h3 className="text-xl font-bold text-[#0b1c30]">
                  {selectedDay.date_label}
                </h3>
                <span className="px-2.5 py-0.5 rounded text-[10px] font-bold bg-[#ffb95f]/25 text-[#824500]">
                  {selectedDay.status === "Review"
                    ? "Ready to Review"
                    : "Finalized"}
                </span>
              </div>

              <div className="mt-6 p-4 rounded-xl bg-[#f8f9ff] border border-slate-200">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                  COMPLIANCE RATE
                </span>
                <div className="mt-1 flex items-baseline justify-between">
                  <span className="text-3xl font-extrabold text-[#006a63]">
                    {selectedDay.compliance_rate}%
                  </span>
                  <span className="text-xs font-medium text-[#434655]">
                    Standard: ≥75%
                  </span>
                </div>
              </div>

              <div className="mt-5 space-y-3 text-xs">
                <div className="flex items-center justify-between py-2 border-b border-slate-100">
                  <span className="font-semibold text-[#0b1c30]">
                    Restorations
                  </span>
                  <span className="font-bold text-[#006a63]">
                    {selectedDay.restorations}
                  </span>
                </div>
                <div className="flex items-center justify-between py-2 border-b border-slate-100">
                  <span className="font-semibold text-[#0b1c30]">
                    Issues / Abandoned
                  </span>
                  <span className="font-bold text-[#ba1a1a]">
                    {selectedDay.issues}
                  </span>
                </div>
                <div className="flex items-center justify-between py-2">
                  <span className="font-semibold text-[#0b1c30]">
                    Inconclusive
                  </span>
                  <span className="font-bold text-[#434655]">
                    {selectedDay.inconclusive}
                  </span>
                </div>
              </div>
            </div>

            <Link
              href="/events"
              className="mt-6 w-full py-2.5 rounded-lg bg-[#004ac6] hover:bg-[#003594] text-white text-center text-xs font-semibold transition-colors block"
            >
              View Day Inspection
            </Link>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
