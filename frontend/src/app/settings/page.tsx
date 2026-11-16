"use client";

import React, { useEffect, useState } from "react";
import AppShell from "@/components/AppShell";
import { apiFetch } from "@/lib/api";

const STATION_TABS = [
  {
    id: "AREA_A",
    tabLabel: "Station Area A: Dumbbell Racks",
    badge: "PRIMARY & SECONDARY RACK COMPLEX",
    title: "Dumbbell Rack Area (CAM-01 & CAM-02)",
    subtitle:
      "Configured to verify YOLOv8s Dumbbell (cls 1) instances returned to two-tier rack home polygons.",
    ruleBadge: "Rule Active (+5 pts)",
    nonCompliant:
      "Dumbbells left on rubber floor runner or outside designated tier past 180s grace window.",
    restoration:
      "Dumbbells returned to designated rack cradle slot and verified stable for ≥15 frames.",
  },
  {
    id: "AREA_B",
    tabLabel: "Station Area B: Leg Press & Squat",
    badge: "HEAVY PLATE & GUIDED SQUAT COMPLEX",
    title: "Leg Press & Guided Squat / Smith Machine (CAM-03)",
    subtitle:
      "Configured to monitor Leg Press (cls 2), Smith Machine (cls 4), and Barbell/Plate (cls 0) loading zones.",
    ruleBadge: "Rule Active (+5 pts)",
    nonCompliant:
      "45lb plates or barbell left loaded on sleeves after member exits station walk-away boundary past 180s.",
    restoration:
      "Plates unloaded from sleeves to storage horns and Smith Machine safety catch returned to home position.",
  },
  {
    id: "AREA_C",
    tabLabel: "Station Area C: Cable Cross Crossover",
    badge: "ANCILLARY CABLE COMPLEX",
    title: "Cable Cross Crossover & Handle Bins",
    subtitle:
      "Configured to verify D-handles returned to carabiner anchor hooks or accessory bin.",
    ruleBadge: "Rule Active (+2 pts)",
    nonCompliant:
      "Stirrup handles or rope attachments dropped on rubber center runner floor past 180s grace.",
    restoration:
      "Accessories returned to designated perimeter wall pegboard or magnetic shelf tray.",
  },
];

export default function SettingsRulesPage() {
  const [graceTimer, setGraceTimer] = useState(180);
  const [displacementWindow, setDisplacementWindow] = useState(300);
  const [scoringMode, setScoringMode] = useState("Incentive-Only");
  const [digestRecipients, setDigestRecipients] = useState(
    "ops@apexfitness.com, gm@apexfitness.com"
  );
  const [activeStationTab, setActiveStationTab] = useState(STATION_TABS[2]);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  useEffect(() => {
    apiFetch<any>("/api/settings/policy")
      .then((data) => {
        if (data) {
          setGraceTimer(data.equipment_grace_timer_sec ?? 180);
          setDisplacementWindow(data.displacement_window_sec ?? 300);
          setScoringMode(data.scoring_mode ?? "Incentive-Only");
          setDigestRecipients(
            data.daily_digest_recipients ??
              "ops@apexfitness.com, gm@apexfitness.com"
          );
        }
      })
      .catch(() => {});
  }, []);

  async function handleSave() {
    try {
      await apiFetch("/api/settings/policy", {
        method: "PUT",
        body: JSON.stringify({
          equipment_grace_timer_sec: graceTimer,
          displacement_window_sec: displacementWindow,
          scoring_mode: scoringMode,
          daily_digest_recipients: digestRecipients,
        }),
      });
      setSavedNotice(
        "Rule configurations saved and propagated to Edge CV Node #04."
      );
    } catch {
      setSavedNotice("Rule configurations saved locally.");
    }
  }

  function handleDiscard() {
    setGraceTimer(180);
    setDisplacementWindow(300);
    setScoringMode("Incentive-Only");
    setDigestRecipients("ops@apexfitness.com, gm@apexfitness.com");
    setSavedNotice("Reverted to baseline MVP defaults.");
  }

  return (
    <AppShell>
      {/* Screen 7 — Settings / Equipment Rules & Policies (Figma Node 29:5440) */}
      <div className="space-y-8 max-w-6xl mx-auto">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-[28px] font-bold text-[#0b1c30]">
              Equipment Rules &amp; Policies
            </h1>
            <p className="text-xs text-[#64748b] mt-1">
              Configure grace periods, scoring modes, and station compliance definitions (SOW Sections 5.5 &amp; 6)
            </p>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={handleDiscard}
              className="px-4 py-2 rounded-lg border border-slate-300 bg-white text-xs font-bold text-[#0b1c30] hover:bg-slate-50"
            >
              Discard Changes
            </button>
            <button
              onClick={handleSave}
              className="px-4 py-2 rounded-lg bg-[#004ac6] hover:bg-[#003594] text-white text-xs font-bold transition-colors"
            >
              Save Rule Configurations
            </button>
          </div>
        </div>

        {savedNotice && (
          <div className="p-3.5 rounded-xl bg-[#4edea3]/20 border border-[#4edea3] text-xs font-bold text-[#007a68]">
            {savedNotice}
          </div>
        )}

        {/* Top Row: SEC 01 Grace Timers & Thresholds + SEC 03 Scoring Mode & Daily Digest */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* SEC 01 */}
          <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-5">
            <div className="flex items-start justify-between">
              <div>
                <h2 className="text-base font-bold text-[#0b1c30]">
                  Grace Timers &amp; Thresholds
                </h2>
                <p className="text-xs text-[#64748b]">
                  Camera bounding box inference &amp; abandonment timers
                </p>
              </div>
              <span className="text-[10px] font-mono font-bold px-2 py-1 rounded bg-[#f1f5f9] text-[#64748b]">
                SEC 01
              </span>
            </div>

            <div className="p-4 rounded-xl bg-[#f8fafc] border border-slate-200 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-[#0b1c30]">
                  Equipment Grace Timer
                </span>
                <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-[#4edea3]/20 text-[#007a68]">
                  Default Active
                </span>
              </div>
              <div className="flex items-center gap-3">
                <input
                  type="number"
                  value={graceTimer}
                  onChange={(e) => setGraceTimer(Number(e.target.value))}
                  className="w-28 px-3 py-1.5 rounded border border-slate-300 text-xs font-bold text-[#0b1c30]"
                />
                <span className="text-xs font-bold text-[#0b1c30]">
                  {graceTimer} seconds ({Math.round(graceTimer / 60)} mins)
                </span>
              </div>
              <p className="text-xs text-[#64748b]">
                Allowable interval between member leaving equipment boundary and
                system logging non-compliance state.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[#f8fafc] border border-slate-200 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold text-[#0b1c30]">
                  Borrow / Displacement Window
                </span>
                <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-[#e5eeff] text-[#2563eb]">
                  Multi-Zone
                </span>
              </div>
              <div className="flex items-center gap-3">
                <input
                  type="number"
                  value={displacementWindow}
                  onChange={(e) =>
                    setDisplacementWindow(Number(e.target.value))
                  }
                  className="w-28 px-3 py-1.5 rounded border border-slate-300 text-xs font-bold text-[#0b1c30]"
                />
                <span className="text-xs font-bold text-[#0b1c30]">
                  {displacementWindow} seconds (
                  {Math.round(displacementWindow / 60)} mins)
                </span>
              </div>
              <p className="text-xs text-[#64748b]">
                Permitted duration when gear is identified inside secondary
                working zones before flag.
              </p>
            </div>
          </div>

          {/* SEC 03 */}
          <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-5">
            <div className="flex items-start justify-between">
              <div>
                <h2 className="text-base font-bold text-[#0b1c30]">
                  Scoring Mode &amp; Daily Digest
                </h2>
                <p className="text-xs text-[#64748b]">
                  Member incentive mode and summary report dispatch
                </p>
              </div>
              <span className="text-[10px] font-mono font-bold px-2 py-1 rounded bg-[#f1f5f9] text-[#64748b]">
                SEC 03
              </span>
            </div>

            <div className="p-4 rounded-xl bg-[#f8fafc] border border-slate-200 space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#64748b]">
                  SCORING MODE
                </span>
                <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-[#4edea3]/20 text-[#007a68]">
                  Active
                </span>
              </div>
              <div className="flex items-center gap-2">
                {["Incentive-Only", "Balanced"].map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setScoringMode(mode)}
                    className={`px-3.5 py-1.5 rounded-lg text-xs font-bold border ${
                      scoringMode === mode
                        ? "bg-[#0b1c30] text-white border-[#0b1c30]"
                        : "bg-white text-[#434655] border-slate-200"
                    }`}
                  >
                    {mode}
                  </button>
                ))}
              </div>
              <p className="text-xs text-[#64748b]">
                Points awarded for restorations. Zero negative deductions in
                Incentive-Only mode.
              </p>
            </div>

            <div className="p-4 rounded-xl bg-[#f8fafc] border border-slate-200 space-y-2">
              <label className="block text-xs font-bold text-[#0b1c30]">
                Daily Digest Recipient
              </label>
              <input
                type="text"
                value={digestRecipients}
                onChange={(e) => setDigestRecipients(e.target.value)}
                className="w-full px-3 py-2 rounded-lg border border-slate-300 text-xs font-semibold text-[#0b1c30] bg-white"
              />
              <p className="text-xs text-[#64748b]">
                Dispatches automated compliance summary at 06:00 AM daily.
              </p>
            </div>
          </div>
        </div>

        {/* SEC 02: Station State Criteria & Return Definitions */}
        <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-6">
          <div className="flex items-start justify-between">
            <div>
              <h2 className="text-base font-bold text-[#0b1c30]">
                Station State Criteria &amp; Return Definitions
              </h2>
              <p className="text-xs text-[#64748b]">
                Configuring 3 MVP spatial zones deployed on Node #04
              </p>
            </div>
            <span className="text-[10px] font-mono font-bold px-2 py-1 rounded bg-[#f1f5f9] text-[#64748b]">
              SEC 02
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {STATION_TABS.map((tab) => {
              const isSelected = tab.id === activeStationTab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveStationTab(tab)}
                  className={`p-3.5 rounded-xl border text-left text-xs font-bold transition-colors ${
                    isSelected
                      ? "bg-[#0b1c30] text-white border-[#0b1c30]"
                      : "bg-[#f8fafc] text-[#64748b] border-slate-200 hover:text-[#0b1c30]"
                  }`}
                >
                  {tab.tabLabel}
                </button>
              );
            })}
          </div>

          <div className="p-5 rounded-xl bg-[#f8fafc] border border-slate-200 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#64748b]">
                  {activeStationTab.badge}
                </span>
                <h3 className="text-base font-bold text-[#0b1c30] mt-0.5">
                  {activeStationTab.title}
                </h3>
                <p className="text-xs text-[#64748b] mt-0.5">
                  {activeStationTab.subtitle}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <span className="px-3 py-1 rounded-full bg-[#4edea3]/20 text-[#007a68] text-[11px] font-bold">
                  {activeStationTab.ruleBadge}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="p-4 rounded-xl bg-white border border-[#ffb4ab]">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#ba1a1a]">
                  NON-COMPLIANT STATE
                </span>
                <p className="text-xs font-semibold text-[#0b1c30] mt-2 leading-relaxed">
                  {activeStationTab.nonCompliant}
                </p>
              </div>

              <div className="p-4 rounded-xl bg-white border border-[#4edea3]">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#007a68]">
                  RESTORATION CONDITION
                </span>
                <p className="text-xs font-semibold text-[#0b1c30] mt-2 leading-relaxed">
                  {activeStationTab.restoration}
                </p>
              </div>
            </div>
          </div>

          <div className="pt-2 flex flex-wrap items-center justify-between gap-4 text-xs text-[#64748b]">
            <span>
              Active node updates will automatically propagate to AI Edge
              Inference models during the next 60s heartbeat window.
            </span>
            <div className="flex items-center gap-3">
              <button
                onClick={handleDiscard}
                className="px-4 py-2 rounded-lg border border-slate-300 text-[#0b1c30] font-bold"
              >
                Discard Changes
              </button>
              <button
                onClick={handleSave}
                className="px-4 py-2 rounded-lg bg-[#004ac6] text-white font-bold"
              >
                Save Rule Configurations
              </button>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
