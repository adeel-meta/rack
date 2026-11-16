"use client";

import React, { useEffect, useState } from "react";
import AppShell from "@/components/AppShell";
import { apiFetch } from "@/lib/api";

export default function OperationalRoiPage() {
  const [interventionMin, setInterventionMin] = useState(3.5);
  const [hourlyWage, setHourlyWage] = useState(22.0);
  const [timeframeTab, setTimeframeTab] = useState<"Weekly" | "Monthly" | "Cumulative">("Monthly");
  const [roiData, setRoiData] = useState({
    estimated_labor_cost_avoided_usd: 3824,
    staff_hours_saved: 173.8,
    restorations_mtd: 2980,
    self_restoration_rate: 77.6,
    dumbbell_savings: 2218.0,
    dumbbell_hours: 100.8,
    plate_savings: 1606.0,
    plate_hours: 73.0,
    progression: [
      { month: "August", savings_usd: 1940, hours_saved: 88.2 },
      { month: "September", savings_usd: 2810, hours_saved: 127.7 },
      { month: "October (MTD)", savings_usd: 3824, hours_saved: 173.8 },
    ],
  });

  useEffect(() => {
    apiFetch<any>("/api/roi")
      .then((res) => {
        if (res?.assumptions) {
          setInterventionMin(res.assumptions.staff_intervention_minutes);
          setHourlyWage(res.assumptions.hourly_wage_usd);
        }
        if (res?.kpis) {
          setRoiData({
            estimated_labor_cost_avoided_usd:
              res.kpis.estimated_labor_cost_avoided_usd,
            staff_hours_saved: res.kpis.staff_hours_saved,
            restorations_mtd: res.kpis.restorations_mtd,
            self_restoration_rate: res.kpis.self_restoration_rate,
            dumbbell_savings:
              res.station_breakdown?.dumbbell_rack_areas?.savings_usd ?? 2218,
            dumbbell_hours:
              res.station_breakdown?.dumbbell_rack_areas?.hours_saved ?? 100.8,
            plate_savings:
              res.station_breakdown?.plate_bays_and_squat_racks?.savings_usd ??
              1606,
            plate_hours:
              res.station_breakdown?.plate_bays_and_squat_racks?.hours_saved ??
              73.0,
            progression: res.progression || roiData.progression,
          });
        }
      })
      .catch(() => {});
  }, []);

  async function handleUpdateProjection() {
    const hours = Number(((2980 * interventionMin) / 60).toFixed(1));
    const totalUsd = Number((hours * hourlyWage).toFixed(2));
    try {
      const res = await apiFetch<any>("/api/roi", {
        method: "PUT",
        body: JSON.stringify({
          staff_intervention_minutes: interventionMin,
          hourly_wage_usd: hourlyWage,
        }),
      });
      if (res?.kpis) {
        setRoiData({
          estimated_labor_cost_avoided_usd:
            res.kpis.estimated_labor_cost_avoided_usd,
          staff_hours_saved: res.kpis.staff_hours_saved,
          restorations_mtd: res.kpis.restorations_mtd,
          self_restoration_rate: res.kpis.self_restoration_rate,
          dumbbell_savings:
            res.station_breakdown.dumbbell_rack_areas.savings_usd,
          dumbbell_hours:
            res.station_breakdown.dumbbell_rack_areas.hours_saved,
          plate_savings:
            res.station_breakdown.plate_bays_and_squat_racks.savings_usd,
          plate_hours:
            res.station_breakdown.plate_bays_and_squat_racks.hours_saved,
          progression: res.progression,
        });
        return;
      }
    } catch {}
    setRoiData((prev) => ({
      ...prev,
      estimated_labor_cost_avoided_usd: Math.round(totalUsd),
      staff_hours_saved: hours,
      dumbbell_savings: Number((totalUsd * 0.58).toFixed(2)),
      dumbbell_hours: Number((hours * 0.58).toFixed(1)),
      plate_savings: Number((totalUsd * 0.42).toFixed(2)),
      plate_hours: Number((hours * 0.42).toFixed(1)),
    }));
  }

  return (
    <AppShell>
      {/* Screen 10 — ROI (Figma Node 29:5119) */}
      <div className="space-y-8 max-w-7xl mx-auto">
        <div>
          <h1 className="text-[28px] font-bold text-[#0b1c30]">
            Operational ROI &amp; Labor Reclamation
          </h1>
          <p className="text-sm text-[#434655] mt-1">
            Estimated staff hours and floor management labor costs avoided
            through member restoration.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Configurable Assumptions + Zone Cards */}
          <div className="lg:col-span-4 space-y-6">
            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-5">
              <div>
                <h2 className="text-base font-bold text-[#0b1c30]">
                  Configurable Assumptions
                </h2>
                <p className="text-xs text-[#434655] mt-1">
                  Adjust labor valuations to reflect current floor scheduling
                  and wages.
                </p>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs font-bold mb-2">
                  <span className="text-[#0b1c30]">
                    Staff Intervention Time
                  </span>
                  <span className="text-[#006a63] bg-[#4edea3]/25 px-2 py-0.5 rounded">
                    {interventionMin.toFixed(1)} min
                  </span>
                </div>
                <input
                  type="range"
                  min={1.0}
                  max={8.0}
                  step={0.5}
                  value={interventionMin}
                  onChange={(e) => setInterventionMin(Number(e.target.value))}
                  className="w-full accent-[#004ac6]"
                />
                <div className="flex justify-between text-[10px] text-[#434655] mt-1">
                  <span>1.0 min</span>
                  <span>3.5 min (Baseline)</span>
                  <span>8.0 min</span>
                </div>
              </div>

              <div>
                <label className="block text-xs font-bold text-[#0b1c30] mb-1.5">
                  Hourly Wage
                </label>
                <div className="flex items-center rounded-lg border border-slate-300 px-3 py-2 bg-[#f8f9ff]">
                  <span className="text-xs font-bold text-[#434655] mr-1">
                    $
                  </span>
                  <input
                    type="number"
                    step="0.5"
                    value={hourlyWage}
                    onChange={(e) => setHourlyWage(Number(e.target.value))}
                    className="w-full text-sm font-bold text-[#0b1c30] bg-transparent focus:outline-none"
                  />
                  <span className="text-[11px] text-[#434655] ml-2">
                    / hour
                  </span>
                </div>
              </div>

              <button
                onClick={handleUpdateProjection}
                className="w-full py-2.5 rounded-lg bg-[#004ac6] hover:bg-[#003594] text-white text-sm font-bold transition-colors"
              >
                Update Projection
              </button>
            </div>

            {/* Zone Cards */}
            <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[#434655]">
                  Restoration Compliance
                </span>
                <span className="font-extrabold text-[#006a63]">82.4%</span>
              </div>
              <h3 className="text-base font-bold text-[#0b1c30]">
                Dumbbell Matrix
              </h3>
              <p className="text-xs text-[#434655]">
                1,728 confirmed member reracks this month.
              </p>
            </div>

            <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[#434655]">
                  Restoration Compliance
                </span>
                <span className="font-extrabold text-[#006a63]">71.8%</span>
              </div>
              <h3 className="text-base font-bold text-[#0b1c30]">
                Heavy Plate Bays
              </h3>
              <p className="text-xs text-[#434655]">
                Prevents heavy 45lb plate abandonment and floor clutter.
              </p>
            </div>
          </div>

          {/* Right Column: 4 ROI KPIs + Progression Chart + Station Breakdown */}
          <div className="lg:col-span-8 space-y-6">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-[#0b1c30] text-white rounded-xl p-5 shadow-sm">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#4edea3] block">
                  ESTIMATED LABOR COST AVOIDED
                </span>
                <div className="mt-2 text-4xl font-extrabold">
                  ${roiData.estimated_labor_cost_avoided_usd.toLocaleString()}
                </div>
                <p className="mt-2 text-xs text-slate-300">
                  Month-to-Date total
                </p>
              </div>

              <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#004ac6] block">
                  STAFF HOURS SAVED
                </span>
                <div className="mt-2 flex items-baseline gap-1">
                  <span className="text-4xl font-extrabold text-[#0b1c30]">
                    {roiData.staff_hours_saved}
                  </span>
                  <span className="text-xs font-bold text-[#434655]">hrs</span>
                </div>
                <p className="mt-2 text-xs text-[#434655]">
                  Cumulative reclaimed shift time
                </p>
              </div>

              <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#434655] block">
                  RESTORATIONS
                </span>
                <div className="mt-2 text-4xl font-extrabold text-[#0b1c30]">
                  {roiData.restorations_mtd.toLocaleString()}
                </div>
                <p className="mt-2 text-[11px] font-bold text-[#006a63]">
                  +412 vs last month
                </p>
              </div>

              <div className="bg-white rounded-xl p-5 border border-slate-200 shadow-sm">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[#434655] block">
                  SELF-RESTORATION RATE
                </span>
                <div className="mt-2 text-4xl font-extrabold text-[#0b1c30]">
                  {roiData.self_restoration_rate}%
                </div>
                <p className="mt-2 text-[11px] font-bold text-[#006a63]">
                  +18.0% lift
                </p>
              </div>
            </div>

            {/* Labor Reclamation Progression */}
            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
                <div>
                  <h2 className="text-base font-bold text-[#0b1c30]">
                    Labor Reclamation Progression
                  </h2>
                  <p className="text-xs text-[#434655]">
                    Monthly realization compared to pre-deployment manual sweeps
                  </p>
                </div>

                <div className="flex items-center gap-1 bg-[#f8f9ff] p-1 rounded-lg border border-slate-200">
                  {(["Weekly", "Monthly", "Cumulative"] as const).map((t) => (
                    <button
                      key={t}
                      onClick={() => setTimeframeTab(t)}
                      className={`px-3 py-1 rounded text-[11px] font-bold ${
                        timeframeTab === t
                          ? "bg-white text-[#004ac6] shadow-sm"
                          : "text-[#434655]"
                      }`}
                    >
                      {t}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-6 items-end h-52 pt-6 px-6 border-b border-slate-100">
                {roiData.progression.map((item, idx) => {
                  const barHeight = Math.min(
                    160,
                    Math.max(40, Math.round((item.savings_usd / 4200) * 160))
                  );
                  const barColors = [
                    "bg-[#0b1c30]",
                    "bg-[#adc6ff]",
                    "bg-[#006a63]",
                  ];
                  return (
                    <div
                      key={item.month}
                      className="flex flex-col items-center"
                    >
                      <span className="text-sm font-extrabold text-[#0b1c30] mb-2">
                        ${item.savings_usd.toLocaleString()}
                      </span>
                      <div
                        style={{ height: `${barHeight}px` }}
                        className={`w-full max-w-[96px] rounded-t-xl ${
                          barColors[idx % barColors.length]
                        }`}
                      />
                      <span className="mt-2.5 text-xs font-semibold text-[#434655]">
                        {item.month}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Station Breakdown */}
            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-base font-bold text-[#0b1c30]">
                    Station Breakdown
                  </h2>
                  <p className="text-xs text-[#434655]">
                    Labor savings organized by operational zones.
                  </p>
                </div>
                <div className="text-right text-xs">
                  <span className="font-bold text-[#0b1c30] block">
                    Distribution
                  </span>
                  <span className="text-[#434655]">58% / 42%</span>
                </div>
              </div>

              <div className="w-full h-3 rounded-full overflow-hidden flex bg-slate-100">
                <div className="bg-[#004ac6] h-full" style={{ width: "58%" }} />
                <div className="bg-[#4edea3] h-full" style={{ width: "42%" }} />
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                <div className="p-4 rounded-xl bg-[#f8f9ff] border border-slate-200 flex items-center justify-between">
                  <div>
                    <h3 className="text-xs font-bold text-[#0b1c30]">
                      Dumbbell Rack Areas
                    </h3>
                    <p className="text-[11px] text-[#434655]">
                      58% share • {roiData.dumbbell_hours} hrs
                    </p>
                  </div>
                  <span className="text-sm font-extrabold text-[#004ac6]">
                    ${roiData.dumbbell_savings.toLocaleString()}
                  </span>
                </div>

                <div className="p-4 rounded-xl bg-[#f8f9ff] border border-slate-200 flex items-center justify-between">
                  <div>
                    <h3 className="text-xs font-bold text-[#0b1c30]">
                      Plate Bays &amp; Squat Racks
                    </h3>
                    <p className="text-[11px] text-[#434655]">
                      42% share • {roiData.plate_hours} hrs
                    </p>
                  </div>
                  <span className="text-sm font-extrabold text-[#006a63]">
                    ${roiData.plate_savings.toLocaleString()}
                  </span>
                </div>
              </div>

              <p className="text-xs text-[#434655] pt-2">
                Estimated labor savings are calculated based on audited member
                restoration events multiplied by your configured wage floor ($
                {hourlyWage.toFixed(2)}/hr).
              </p>
            </div>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
