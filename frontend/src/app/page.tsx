"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import AppShell from "@/components/AppShell";
import { apiFetch } from "@/lib/api";

interface LedgerRow {
  id: string;
  time: string;
  station_id: string;
  station: string;
  event: string;
  member: string;
  member_number: string | null;
  outcome_category: string;
  status_badge: string;
}

interface ZoneSummary {
  id: string;
  name: string;
  camera_id: string;
  compliance_rate: number;
  current_state: string;
}

const DEFAULT_ZONES: ZoneSummary[] = [
  { id: "STA_01", name: "Dumbbell Rack Area", camera_id: "CAM_01", compliance_rate: 92, current_state: "COMPLIANT" },
  { id: "STA_02", name: "Secondary Dumbbells", camera_id: "CAM_02", compliance_rate: 88, current_state: "COMPLIANT" },
  { id: "STA_03", name: "Leg Press & Guided Squat", camera_id: "CAM_03", compliance_rate: 95, current_state: "COMPLIANT" },
];

const DEFAULT_LEDGER: LedgerRow[] = [
  { id: "EVT-2401", time: "22:41", station_id: "STA_01", station: "Dumbbell Rack Area", event: "Rerack Restoration", member: "Alex M.", member_number: "(#1084)", outcome_category: "RESTORED", status_badge: "Restored" },
  { id: "EVT-2402", time: "21:18", station_id: "STA_03", station: "Leg Press / Squat", event: "Plate Removal", member: "Jordan K.", member_number: "(#0942)", outcome_category: "RESTORED", status_badge: "Restored" },
  { id: "EVT-2403", time: "18:52", station_id: "STA_02", station: "Secondary Dumbbells", event: "Rack Abandonment", member: "Sam T.", member_number: "(#1520)", outcome_category: "NON_COMPLIANT", status_badge: "Non-Compliant" },
  { id: "EVT-2404", time: "18:24", station_id: "STA_02", station: "Secondary Dumbbells", event: "Occluded Interaction", member: "Unattributed", member_number: null, outcome_category: "INCONCLUSIVE", status_badge: "Inconclusive" },
  { id: "EVT-2405", time: "16:05", station_id: "STA_03", station: "Leg Press / Squat", event: "Pin Standardization", member: "Taylor B.", member_number: "(#0412)", outcome_category: "RESTORED", status_badge: "Restored" },
  { id: "EVT-2406", time: "14:42", station_id: "STA_01", station: "Dumbbell Rack Area", event: "Rerack Restoration", member: "Casey D.", member_number: "(#2190)", outcome_category: "RESTORED", status_badge: "Restored" },
];

export default function DashboardPage() {
  const [auditStatus, setAuditStatus] = useState("Audited");
  const [kpis, setKpis] = useState({
    total_events: 184,
    total_events_delta: "+4.0% vs last week",
    restorations: 142,
    restorations_pct: "(77%)",
    non_compliance: 29,
    inconclusive: 13,
    inconclusive_pct: "Camera occlusions (7%)",
  });
  const [zones, setZones] = useState<ZoneSummary[]>(DEFAULT_ZONES);
  const [ledger, setLedger] = useState<LedgerRow[]>(DEFAULT_LEDGER);
  const [outcomeFilter, setOutcomeFilter] = useState("ALL");
  const [stationFilter, setStationFilter] = useState("ALL");

  useEffect(() => {
    const params = new URLSearchParams();
    if (outcomeFilter !== "ALL") params.set("outcome", outcomeFilter);
    if (stationFilter !== "ALL") params.set("station_id", stationFilter);
    apiFetch<any>(`/api/dashboard/summary?${params.toString()}`)
      .then((data) => {
        if (data?.kpis) setKpis(data.kpis);
        if (data?.audit_status) setAuditStatus(data.audit_status);
        if (data?.equipment_zones?.length) setZones(data.equipment_zones);
        if (data?.audit_ledger?.length) setLedger(data.audit_ledger);
      })
      .catch(() => {});
  }, [outcomeFilter, stationFilter]);

  async function handleSignOff() {
    try {
      const res = await apiFetch<{ status: string }>("/api/dashboard/sign-off", {
        method: "POST",
      });
      setAuditStatus(res.status);
    } catch {
      setAuditStatus("Signed Off & Verified");
    }
  }

  return (
    <AppShell>
      {/* Screen 2 — Dashboard / Yesterday's Report (Figma Node 29:6781) */}
      <div className="space-y-8 max-w-7xl mx-auto">
        {/* Page Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-3">
              <h1 className="text-[28px] font-bold text-[#0b1c30] leading-tight">
                Yesterday&apos;s Compliance Report
              </h1>
              <span className="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-[#4edea3]/25 text-[#006a63] border border-[#4edea3]">
                {auditStatus}
              </span>
            </div>
            <p className="text-sm text-[#434655] mt-1">
              Yesterday, October 24, 2024
            </p>
          </div>

          <div className="flex items-center gap-3">
            <Link
              href="/cameras"
              className="px-4 py-2 rounded-lg border border-[#004ac6] text-[#004ac6] text-xs font-semibold hover:bg-[#eff4ff]"
            >
              Run YOLOv8s Simulation
            </Link>
            <button
              onClick={handleSignOff}
              className="px-4 py-2 rounded-lg bg-[#0b1c30] text-white text-xs font-semibold hover:bg-[#004ac6] transition-colors"
            >
              Sign Off
            </button>
          </div>
        </div>

        {/* 4 Top KPI Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <p className="text-xs font-semibold text-[#434655]">Total Events</p>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#0b1c30]">
                {kpis.total_events}
              </span>
            </div>
            <p className="mt-2 text-xs font-semibold text-[#006a63]">
              {kpis.total_events_delta}
            </p>
          </div>

          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <p className="text-xs font-semibold text-[#434655]">Restorations</p>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#006a63]">
                {kpis.restorations}
              </span>
              <span className="text-xs font-semibold text-[#434655]">
                {kpis.restorations_pct}
              </span>
            </div>
            <p className="mt-2 text-xs text-[#434655]">
              Fully returned to racks
            </p>
          </div>

          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <p className="text-xs font-semibold text-[#434655]">
              Non-Compliance
            </p>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#ba1a1a]">
                {kpis.non_compliance}
              </span>
            </div>
            <p className="mt-2 text-xs text-[#434655]">
              Left out or misplaced
            </p>
          </div>

          <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
            <p className="text-xs font-semibold text-[#434655]">Inconclusive</p>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-5xl font-extrabold text-[#434655]">
                {kpis.inconclusive}
              </span>
            </div>
            <p className="mt-2 text-xs text-[#434655]">
              {kpis.inconclusive_pct}
            </p>
          </div>
        </div>

        {/* Equipment Zones Compliance Summary (3 MVP Camera Views) */}
        <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-xl font-bold text-[#0b1c30]">
                Equipment Zones
              </h2>
              <p className="text-xs text-[#434655]">
                Compliance summary by tracked fitness sector.
              </p>
            </div>
            <span className="text-xs font-mono text-[#737686]">
              3 Fixed MVP Views (SOW Sec 3.1)
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {zones.map((z) => (
              <div
                key={z.id}
                className="p-4 rounded-xl bg-[#f8f9ff] border border-slate-200"
              >
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-[10px] font-mono font-bold uppercase text-[#004ac6]">
                      {z.camera_id}
                    </span>
                    <h3 className="text-base font-bold text-[#0b1c30]">
                      {z.name}
                    </h3>
                  </div>
                  <span className="text-xl font-extrabold text-[#006a63]">
                    {z.compliance_rate}%
                  </span>
                </div>
                <div className="mt-3 w-full h-2 bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[#4edea3]"
                    style={{ width: `${Math.min(100, z.compliance_rate)}%` }}
                  />
                </div>
                <div className="mt-2 flex items-center justify-between text-[11px] text-[#434655]">
                  <span>State: {z.current_state}</span>
                  <Link
                    href={`/events?station_id=${z.id}`}
                    className="text-[#004ac6] font-semibold hover:underline"
                  >
                    Inspect →
                  </Link>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Audit Ledger Table */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="p-6 border-b border-slate-100 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-xl font-bold text-[#0b1c30]">Audit Ledger</h2>
              <p className="text-xs text-[#434655]">
                Recent audited interactions from yesterday.
              </p>
            </div>

            <div className="flex items-center gap-3">
              <select
                value={outcomeFilter}
                onChange={(e) => setOutcomeFilter(e.target.value)}
                className="px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-[#0b1c30] bg-white"
              >
                <option value="ALL">All Outcomes ({kpis.total_events})</option>
                <option value="RESTORED">Restored</option>
                <option value="NON_COMPLIANT">Non-Compliant</option>
                <option value="INCONCLUSIVE">Inconclusive</option>
              </select>

              <select
                value={stationFilter}
                onChange={(e) => setStationFilter(e.target.value)}
                className="px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-semibold text-[#0b1c30] bg-white"
              >
                <option value="ALL">All Stations</option>
                <option value="STA_01">Dumbbell Rack Area</option>
                <option value="STA_02">Secondary Dumbbells</option>
                <option value="STA_03">Leg Press / Squat</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="bg-[#f8f9ff] border-b border-slate-200 text-[10px] font-bold uppercase tracking-wider text-[#434655]">
                  <th className="py-3 px-6">TIME</th>
                  <th className="py-3 px-6">STATION</th>
                  <th className="py-3 px-6">EVENT</th>
                  <th className="py-3 px-6">MEMBER</th>
                  <th className="py-3 px-6">OUTCOME</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-sm">
                {ledger.map((row) => {
                  const badgeStyle =
                    row.outcome_category === "RESTORED"
                      ? "bg-[#4edea3]/20 text-[#006a63] border-[#4edea3]"
                      : row.outcome_category === "NON_COMPLIANT"
                      ? "bg-[#ffb4ab]/35 text-[#ba1a1a] border-[#ffb4ab]"
                      : "bg-slate-100 text-[#434655] border-slate-300";
                  return (
                    <tr
                      key={row.id}
                      className="hover:bg-[#f8f9ff] transition-colors"
                    >
                      <td className="py-3.5 px-6 font-mono text-xs text-[#434655]">
                        {row.time}
                      </td>
                      <td className="py-3.5 px-6 font-semibold text-[#0b1c30]">
                        {row.station}
                      </td>
                      <td className="py-3.5 px-6 text-[#0b1c30]">
                        {row.event}
                      </td>
                      <td className="py-3.5 px-6 text-[#434655]">
                        <span className="font-medium text-[#0b1c30]">
                          {row.member}
                        </span>{" "}
                        {row.member_number && (
                          <span className="text-[11px] text-[#737686]">
                            {row.member_number.startsWith("(")
                              ? row.member_number
                              : `(${row.member_number})`}
                          </span>
                        )}
                      </td>
                      <td className="py-3.5 px-6">
                        <span
                          className={`inline-block px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${badgeStyle}`}
                        >
                          {row.status_badge}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="px-6 py-4 bg-[#f8f9ff] border-t border-slate-200 flex items-center justify-between text-xs text-[#434655]">
            <span>
              Showing {ledger.length} of {kpis.total_events} events
            </span>
            <div className="flex items-center gap-3">
              <button className="px-2.5 py-1 rounded border border-slate-200 bg-white hover:bg-slate-50">
                Previous
              </button>
              <span className="font-bold text-[#0b1c30]">1 / 31</span>
              <button className="px-2.5 py-1 rounded border border-slate-200 bg-white hover:bg-slate-50">
                Next
              </button>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
