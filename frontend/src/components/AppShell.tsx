"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV_ITEMS = [
  { href: "/", label: "Dashboard", badge: "Report" },
  { href: "/history", label: "History", badge: "Logs" },
  { href: "/events", label: "Events", badge: "Evidence" },
  { href: "/members", label: "Add Member", badge: "Roster" },
  { href: "/settings", label: "Settings", badge: "Rules" },
  { href: "/roi", label: "ROI", badge: "Labor" },
  { href: "/standings", label: "Gym LED Display", badge: "Live" },
  { href: "/cameras", label: "3-Cam CV Studio", badge: "YOLOv8s" },
];

export default function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();

  return (
    <div className="min-h-screen flex bg-[#f8f9ff] text-[#0b1c30]">
      {/* Persistent Left Sidebar (Figma 29:6781 / 29:6428 / 29:6149 / 29:5440 / 29:5119) */}
      <aside className="hidden md:flex w-64 bg-white border-r border-slate-200 flex-col justify-between shrink-0">
        <div>
          <div className="px-6 py-5 border-b border-slate-100 flex items-center justify-between">
            <div>
              <div className="flex items-center gap-2">
                <span className="h-3 w-3 rounded-full bg-[#4edea3] inline-block" />
                <span className="text-lg font-extrabold tracking-tight text-[#0b1c30]">
                  ALL RACK
                </span>
              </div>
              <p className="text-[10px] font-semibold uppercase tracking-widest text-[#434655] mt-0.5">
                AI Compliance &amp; Reward MVP
              </p>
            </div>
            <span className="text-[10px] font-mono bg-[#eff4ff] text-[#004ac6] px-2 py-0.5 rounded font-semibold">
              v1.4.2
            </span>
          </div>

          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => {
              const isActive =
                item.href === "/"
                  ? pathname === "/"
                  : pathname?.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`flex items-center justify-between px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-[#0b1c30] text-white shadow-sm"
                      : "text-[#434655] hover:bg-[#eff4ff] hover:text-[#0b1c30]"
                  }`}
                >
                  <span>{item.label}</span>
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded font-semibold ${
                      isActive
                        ? "bg-[#4edea3] text-[#0b1c30]"
                        : "bg-slate-100 text-[#737686]"
                    }`}
                  >
                    {item.badge}
                  </span>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-100 space-y-3">
          <div className="bg-[#f8f9ff] border border-slate-200 rounded-lg p-3">
            <div className="flex items-center justify-between text-xs font-semibold text-[#0b1c30]">
              <span>Edge CV Node #04</span>
              <span className="text-[#006a63] flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[#4edea3]" /> 3/3 Cams
              </span>
            </div>
            <p className="text-[11px] text-[#434655] mt-1 font-mono truncate">
              ALL_Rack_YOLOv8s_baselineB.pt
            </p>
            <div className="mt-1.5 flex items-center justify-between text-[10px] text-[#737686]">
              <span>mAP@50: 97.4%</span>
              <span>Prec: 96.7%</span>
            </div>
          </div>

          <Link
            href="/login"
            className="block text-center text-xs font-semibold text-[#434655] hover:text-[#004ac6] py-1.5 border border-slate-200 rounded-md bg-white"
          >
            Operator Console Login →
          </Link>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Operator Bar */}
        <header className="h-16 bg-white border-b border-slate-200 px-4 md:px-8 flex items-center justify-between shrink-0">
          <div className="flex items-center gap-3">
            <span className="md:hidden text-sm font-extrabold">ALL RACK</span>
            <span className="hidden md:inline text-xs font-semibold uppercase tracking-wider px-2.5 py-1 rounded bg-[#eff4ff] text-[#004ac6]">
              3-Camera Fixed MVP Boundary
            </span>
            <span className="text-xs text-[#434655] hidden md:inline">
              CAM-01 Dumbbell Rack • CAM-02 Secondary Dumbbells • CAM-03 Leg Press &amp; Guided Squat
            </span>
          </div>

          <div className="flex items-center gap-3">
            <Link
              href="/members"
              className="px-3.5 py-1.5 rounded-lg bg-[#0b1c30] text-white text-xs font-semibold hover:bg-[#004ac6] transition-colors"
            >
              + Add Member
            </Link>
            <div className="flex items-center gap-2 pl-2 border-l border-slate-200">
              <div className="h-8 w-8 rounded-full bg-[#e5eeff] text-[#004ac6] flex items-center justify-center text-xs font-bold">
                AD
              </div>
              <div className="hidden lg:block text-xs">
                <div className="font-semibold text-[#0b1c30]">Admin</div>
                <div className="text-[10px] text-[#737686]">Shift Lead</div>
              </div>
            </div>
          </div>
        </header>

        <nav aria-label="Mobile navigation" className="md:hidden flex gap-2 overflow-x-auto border-b border-slate-200 bg-white p-3">
          {NAV_ITEMS.map((item) => <Link key={item.href} href={item.href}
            className={`shrink-0 rounded-lg px-3 py-2 text-xs font-semibold ${pathname === item.href ? "bg-[#0b1c30] text-white" : "text-slate-700 bg-slate-50"}`}>{item.label}</Link>)}
        </nav>
        <main className="flex-1 p-4 md:p-8 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
}
