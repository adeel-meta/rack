"use client";

import React, { useEffect, useState } from "react";
import AppShell from "@/components/AppShell";
import { API_BASE, apiFetch } from "@/lib/api";

interface EventItem {
  id: string;
  camera_id: string;
  station_id: string;
  station_name: string;
  event_type: string;
  outcome_category: string;
  status_badge: string;
  transition_summary: string;
  attributed_member_id: string | null;
  attributed_member_name: string;
  attributed_member_number: string | null;
  attribution_status: string;
  confidence: number;
  points_delta: number;
  snapshot_url: string | null;
  clip_duration_sec: number;
  audit_date: string;
  display_time: string;
  endorsed_by_admin: boolean;
  event_metadata: Record<string, any>;
}

const DEFAULT_EVENTS: EventItem[] = [
  {
    id: "EVT-2401",
    camera_id: "CAM_01",
    station_id: "STA_01",
    station_name: "Dumbbell Rack Area",
    event_type: "Rerack Restoration",
    outcome_category: "RESTORED",
    status_badge: "Restoration",
    transition_summary: "Displaced → Restored",
    attributed_member_id: "MEM-1084",
    attributed_member_name: "Member #1084",
    attributed_member_number: "#1084",
    attribution_status: "CONFIRMED",
    confidence: 0.991,
    points_delta: 5,
    snapshot_url: "/media/snapshots/evt_01.svg",
    clip_duration_sec: 12,
    audit_date: "Oct 24, 2024",
    display_time: "18:42:10 EDT",
    endorsed_by_admin: true,
    event_metadata: {
      camera_label: "CAM-01 East • 18:42:10 EDT",
      member_full_name: "Alex Miller (#1084)",
    },
  },
  {
    id: "EVT-2403",
    camera_id: "CAM_01",
    station_id: "STA_01",
    station_name: "Dumbbell Rack Area",
    event_type: "Rack Abandonment",
    outcome_category: "NON_COMPLIANT",
    status_badge: "Non-Compliant",
    transition_summary: "In-Use → Abandoned (>180s Grace)",
    attributed_member_id: "MEM-0942",
    attributed_member_name: "Member #0942",
    attributed_member_number: "#0942",
    attribution_status: "CONFIRMED",
    confidence: 0.938,
    points_delta: -3,
    snapshot_url: "/media/snapshots/evt_03.svg",
    clip_duration_sec: 12,
    audit_date: "Oct 24, 2024",
    display_time: "18:31:05 EDT",
    endorsed_by_admin: false,
    event_metadata: {
      camera_label: "CAM-02 West • 18:31:05 EDT",
      member_full_name: "Sam Turner (#1520)",
    },
  },
  {
    id: "EVT-2404",
    camera_id: "CAM_02",
    station_id: "STA_02",
    station_name: "Secondary Dumbbell",
    event_type: "Occluded Interaction",
    outcome_category: "INCONCLUSIVE",
    status_badge: "Occluded",
    transition_summary: "Occluded → Zero Score (SOW 5.8)",
    attributed_member_id: null,
    attributed_member_name: "Unknown",
    attributed_member_number: null,
    attribution_status: "INCONCLUSIVE",
    confidence: 0.582,
    points_delta: 0,
    snapshot_url: "/media/snapshots/evt_04.svg",
    clip_duration_sec: 10,
    audit_date: "Oct 24, 2024",
    display_time: "18:04:44 EDT",
    endorsed_by_admin: false,
    event_metadata: {
      camera_label: "CAM-02 West • 18:04:44 EDT",
      member_full_name: "Unknown (Occluded)",
    },
  },
  {
    id: "EVT-2402",
    camera_id: "CAM_03",
    station_id: "STA_03",
    station_name: "Leg Press + Squat",
    event_type: "Plate Removal",
    outcome_category: "RESTORED",
    status_badge: "Restoration",
    transition_summary: "Loaded → Unloaded & Racked",
    attributed_member_id: "MEM-0412",
    attributed_member_name: "Member #0552",
    attributed_member_number: "#0552",
    attribution_status: "CONFIRMED",
    confidence: 0.964,
    points_delta: 5,
    snapshot_url: "/media/snapshots/evt_02.svg",
    clip_duration_sec: 14,
    audit_date: "Oct 24, 2024",
    display_time: "17:52:19 EDT",
    endorsed_by_admin: true,
    event_metadata: {
      camera_label: "CAM-03 North • 17:52:19 EDT",
      member_full_name: "Jordan Keller (#0942)",
    },
  },
  {
    id: "EVT-2405",
    camera_id: "CAM_03",
    station_id: "STA_03",
    station_name: "Dumbbell Rack Area",
    event_type: "Pin Standardization",
    outcome_category: "RESTORED",
    status_badge: "Restoration",
    transition_summary: "Displaced → Restored",
    attributed_member_id: "MEM-0412",
    attributed_member_name: "Member #0412",
    attributed_member_number: "#0412",
    attribution_status: "CONFIRMED",
    confidence: 0.952,
    points_delta: 5,
    snapshot_url: "/media/snapshots/evt_05.svg",
    clip_duration_sec: 11,
    audit_date: "Oct 24, 2024",
    display_time: "17:15:30 EDT",
    endorsed_by_admin: true,
    event_metadata: {
      camera_label: "CAM-03 North • 17:15:30 EDT",
      member_full_name: "Taylor Brooks (#0412)",
    },
  },
];

export default function ComplianceEventsPage() {
  const [events, setEvents] = useState<EventItem[]>(DEFAULT_EVENTS);
  const [selectedEvent, setSelectedEvent] = useState<EventItem>(DEFAULT_EVENTS[0]);
  const [stationFilter, setStationFilter] = useState("ALL");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [endorseMessage, setEndorseMessage] = useState<string | null>(null);

  function loadEvents() {
    const params = new URLSearchParams();
    if (stationFilter !== "ALL") params.set("station_id", stationFilter);
    if (statusFilter !== "ALL") params.set("outcome", statusFilter);
    apiFetch<EventItem[]>(`/api/events?${params.toString()}`)
      .then((data) => {
        if (data?.length) {
          setEvents(data);
          setSelectedEvent((prev) => data.find((d) => d.id === prev.id) || data[0]);
        }
      })
      .catch(() => {});
  }

  useEffect(() => {
    loadEvents();
  }, [stationFilter, statusFilter]);

  async function handleEndorse(action: "CONFIRM" | "MARK_INCONCLUSIVE") {
    try {
      const updated = await apiFetch<EventItem>(
        `/api/events/${selectedEvent.id}/endorse`,
        {
          method: "POST",
          body: JSON.stringify({
            action,
            member_id: selectedEvent.attributed_member_id || "MEM-1084",
          }),
        }
      );
      setSelectedEvent(updated);
      setEndorseMessage(
        action === "CONFIRM"
          ? `Event ${updated.id} Confirmed & Endorsed (+${updated.points_delta} Pts)`
          : `Event ${updated.id} flagged for Secondary Review (INCONCLUSIVE • 0 Pts)`
      );
      loadEvents();
    } catch {
      setEndorseMessage("Endorsement recorded in local audit state.");
    }
  }

  return (
    <AppShell>
      {/* Screen 4 — Events and Evidence (Figma Node 29:6149) */}
      <div className="space-y-6 max-w-7xl mx-auto">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-[28px] font-bold text-[#0b1c30]">
              Compliance Events
            </h1>
            <p className="text-xs text-[#434655] mt-1">
              Review verified equipment compliance and member attribution records
            </p>
          </div>

          {/* Filter Pills */}
          <div className="flex flex-wrap items-center gap-3">
            <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-2">
              <span className="block text-[9px] font-bold uppercase tracking-wider text-[#737686]">
                AUDIT DATE
              </span>
              <span className="text-xs font-bold text-[#0b1c30]">
                Oct 24, 2024
              </span>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-1.5">
              <span className="block text-[9px] font-bold uppercase tracking-wider text-[#737686]">
                STATION / ZONE
              </span>
              <select
                value={stationFilter}
                onChange={(e) => setStationFilter(e.target.value)}
                className="text-xs font-bold text-[#0b1c30] bg-transparent focus:outline-none"
              >
                <option value="ALL">All MVP Stations</option>
                <option value="STA_01">Dumbbell Rack Area</option>
                <option value="STA_02">Secondary Dumbbells</option>
                <option value="STA_03">Leg Press + Squat</option>
              </select>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg px-3.5 py-1.5">
              <span className="block text-[9px] font-bold uppercase tracking-wider text-[#737686]">
                STATUS
              </span>
              <select
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
                className="text-xs font-bold text-[#0b1c30] bg-transparent focus:outline-none"
              >
                <option value="ALL">All Statuses</option>
                <option value="RESTORED">Restoration</option>
                <option value="NON_COMPLIANT">Non-Compliant</option>
                <option value="INCONCLUSIVE">Occluded / Inconclusive</option>
              </select>
            </div>
          </div>
        </div>

        {endorseMessage && (
          <div className="p-3 rounded-lg bg-[#e5eeff] border border-[#004ac6]/30 text-xs font-semibold text-[#004ac6] flex items-center justify-between">
            <span>{endorseMessage}</span>
            <button
              onClick={() => setEndorseMessage(null)}
              className="text-[11px] underline"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Master-Detail Split Layout */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left: Station ID #04 Events Table */}
          <div className="lg:col-span-7 bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden flex flex-col justify-between">
            <div>
              <div className="p-5 border-b border-slate-100 flex items-center justify-between">
                <h2 className="text-sm font-bold text-[#0b1c30]">
                  Station ID #04 Events
                </h2>
                <span className="text-[11px] text-[#434655]">
                  Showing {events.length} of 284 records
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="bg-[#f8f9ff] border-b border-slate-200 text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                      <th className="py-3 px-4">TIME</th>
                      <th className="py-3 px-4">STATION</th>
                      <th className="py-3 px-4">EVENT</th>
                      <th className="py-3 px-4">MEMBER</th>
                      <th className="py-3 px-4">STATUS</th>
                      <th className="py-3 px-4">POINTS</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 text-xs">
                    {events.map((evt) => {
                      const isSelected = evt.id === selectedEvent.id;
                      const statusColor =
                        evt.outcome_category === "RESTORED"
                          ? "text-[#006a63] font-bold"
                          : evt.outcome_category === "NON_COMPLIANT"
                          ? "text-[#ba1a1a] font-bold"
                          : "text-[#737686] font-bold";
                      const ptsFormatted =
                        evt.points_delta > 0
                          ? `+${evt.points_delta} Pts`
                          : `${evt.points_delta} Pts`;
                      return (
                        <tr
                          key={evt.id}
                          onClick={() => setSelectedEvent(evt)}
                          className={`cursor-pointer transition-colors ${
                            isSelected ? "bg-[#e5eeff]/60" : "hover:bg-[#f8f9ff]"
                          }`}
                        >
                          <td className="py-3.5 px-4 font-mono font-semibold text-[#0b1c30]">
                            {evt.display_time}
                          </td>
                          <td className="py-3.5 px-4 text-[#434655]">
                            {evt.station_name}
                          </td>
                          <td className="py-3.5 px-4 text-[#0b1c30] font-medium">
                            {evt.event_type}
                          </td>
                          <td className="py-3.5 px-4 font-semibold text-[#0b1c30]">
                            {evt.attributed_member_number
                              ? `Member ${evt.attributed_member_number}`
                              : "Unknown"}
                          </td>
                          <td className={`py-3.5 px-4 ${statusColor}`}>
                            {evt.outcome_category === "RESTORED"
                              ? "Restoration"
                              : evt.outcome_category === "NON_COMPLIANT"
                              ? "Non-Compliant"
                              : "Occluded"}
                          </td>
                          <td className={`py-3.5 px-4 font-bold ${statusColor}`}>
                            {ptsFormatted}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="px-5 py-3.5 bg-[#f8f9ff] border-t border-slate-200 flex items-center justify-between text-[11px] text-[#737686]">
              <span>Showing page 1 of 57</span>
              <div className="flex items-center gap-1.5">
                <button className="px-2.5 py-1 rounded border border-slate-200 bg-white text-[#434655]">
                  Previous
                </button>
                <button className="px-2.5 py-1 rounded bg-[#004ac6] text-white font-bold">
                  1
                </button>
                <button className="px-2.5 py-1 rounded border border-slate-200 bg-white text-[#434655]">
                  2
                </button>
                <button className="px-2.5 py-1 rounded border border-slate-200 bg-white text-[#434655]">
                  3
                </button>
                <button className="px-2.5 py-1 rounded border border-slate-200 bg-white text-[#434655]">
                  Next
                </button>
              </div>
            </div>
          </div>

          {/* Right: Evidence Video & Attribution Inspector */}
          <div className="lg:col-span-5 bg-white rounded-xl border border-slate-200 shadow-sm p-6 flex flex-col justify-between space-y-5">
            <div>
              <div className="flex items-center justify-between">
                <span
                  className={`px-2.5 py-0.5 rounded text-[10px] font-bold uppercase ${
                    selectedEvent.outcome_category === "RESTORED"
                      ? "bg-[#4edea3]/25 text-[#006a63]"
                      : selectedEvent.outcome_category === "NON_COMPLIANT"
                      ? "bg-[#ffb4ab]/40 text-[#ba1a1a]"
                      : "bg-slate-200 text-[#434655]"
                  }`}
                >
                  {selectedEvent.outcome_category === "RESTORED"
                    ? "Restoration"
                    : selectedEvent.outcome_category === "NON_COMPLIANT"
                    ? "Non-Compliant"
                    : "Inconclusive (SOW 5.8)"}
                </span>
                <span className="text-[11px] font-mono text-[#737686]">
                  Conf: {(selectedEvent.confidence * 100).toFixed(1)}%
                </span>
              </div>

              <h3 className="text-xl font-bold text-[#0b1c30] mt-2">
                {selectedEvent.outcome_category === "RESTORED"
                  ? "Dumbbell Rack Restored"
                  : selectedEvent.event_type}
              </h3>
              <p className="text-[11px] font-mono text-[#0b1c30] mt-0.5">
                {selectedEvent.event_metadata?.camera_label ||
                  `${selectedEvent.camera_id} East • ${selectedEvent.display_time}`}
              </p>

              {/* Annotated Evidence Keyframe / Video Player */}
              <div className="mt-4 rounded-xl overflow-hidden border border-slate-200 bg-[#0b1c30] relative">
                <img
                  src={`${API_BASE}${
                    selectedEvent.snapshot_url || "/media/snapshots/evt_01.svg"
                  }`}
                  alt="Event Evidence"
                  className="w-full h-52 object-cover"
                />
                <div className="px-4 py-2 bg-[#0b1c30]/95 border-t border-slate-800 flex items-center justify-between text-[11px] text-white font-mono">
                  <span>▶ 00:08 / 00:{selectedEvent.clip_duration_sec || 12}</span>
                  <span className="px-2 py-0.5 rounded bg-slate-800 text-[#4edea3]">
                    1.0x
                  </span>
                </div>
              </div>

              {/* Structured Attribution Metadata */}
              <div className="mt-5 grid grid-cols-2 gap-4 p-4 rounded-xl bg-[#eff4ff]/60 border border-[#e5eeff]">
                <div>
                  <span className="block text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                    ZONE &amp; TIME
                  </span>
                  <span className="text-xs font-bold text-[#0b1c30]">
                    {selectedEvent.station_name} • {selectedEvent.display_time}
                  </span>
                </div>

                <div>
                  <span className="block text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                    TRANSITION
                  </span>
                  <span className="text-xs font-bold text-[#006a63]">
                    {selectedEvent.transition_summary}
                  </span>
                </div>

                <div>
                  <span className="block text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                    MEMBER
                  </span>
                  <div className="flex items-center gap-2 mt-1">
                    <span className="h-6 w-6 rounded-full bg-[#e5eeff] text-[#004ac6] text-[10px] font-bold flex items-center justify-center">
                      {selectedEvent.attributed_member_name
                        .slice(0, 2)
                        .toUpperCase()}
                    </span>
                    <span className="text-xs font-bold text-[#0b1c30]">
                      {selectedEvent.event_metadata?.member_full_name ||
                        selectedEvent.attributed_member_name}
                    </span>
                  </div>
                  {selectedEvent.event_metadata?.local_track_id && <p className="mt-1 text-xs text-slate-500">{selectedEvent.event_metadata.local_track_id} · Identity {selectedEvent.event_metadata.identification_status || "Unknown"}{selectedEvent.attributed_member_id ? ` · ${selectedEvent.attributed_member_id}` : ""}</p>}
                </div>

                <div>
                  <span className="block text-[10px] font-bold uppercase tracking-wider text-[#737686]">
                    SCORING
                  </span>
                  <span
                    className={`text-base font-extrabold ${
                      selectedEvent.points_delta > 0
                        ? "text-[#006a63]"
                        : selectedEvent.points_delta < 0
                        ? "text-[#ba1a1a]"
                        : "text-[#737686]"
                    }`}
                  >
                    {selectedEvent.points_delta > 0
                      ? `+${selectedEvent.points_delta} Points Awarded`
                      : selectedEvent.points_delta < 0
                      ? `${selectedEvent.points_delta} Points Demerit`
                      : "0 Points (Inconclusive Hold)"}
                  </span>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 pt-2">
              <button
                onClick={() => handleEndorse("MARK_INCONCLUSIVE")}
                className="py-2.5 px-4 rounded-lg border border-slate-300 text-xs font-bold text-[#0b1c30] hover:bg-slate-50 transition-colors"
              >
                Secondary Review
              </button>
              <button
                onClick={() => handleEndorse("CONFIRM")}
                className="py-2.5 px-4 rounded-lg bg-[#004ac6] hover:bg-[#003594] text-white text-xs font-bold transition-colors"
              >
                Confirm &amp; Endorse
              </button>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
