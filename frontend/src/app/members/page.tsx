"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import AppShell from "@/components/AppShell";
import { apiFetch } from "@/lib/api";

interface MemberItem {
  id: string;
  member_number: string;
  full_name: string;
  short_name: string;
  email: string;
  phone: string;
  account_state: string;
  membership_tier: string;
  is_checked_in: boolean;
  points: number;
  restorations_count: number;
  rerack_rate: number;
  face_enrollment_status: string;
}

export default function AddGymMemberPage() {
  const [memberId, setMemberId] = useState("MEM-8492");
  const [accountState, setAccountState] = useState<"Active" | "Suspended">("Active");
  const [fullName, setFullName] = useState("Jordan Miller");
  const [email, setEmail] = useState("jordan.miller@example.com");
  const [phone, setPhone] = useState("(555) 234-8901");
  const [tier, setTier] = useState(
    "Annual Pro Tier — Unrestricted Facilities ($799.00 / yr)"
  );
  const [effectiveDate, setEffectiveDate] = useState("2026-01-01");
  const [expirationDate, setExpirationDate] = useState("2027-01-01");
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [roster, setRoster] = useState<MemberItem[]>([]);

  function loadRoster() {
    apiFetch<MemberItem[]>("/api/members")
      .then((data) => {
        if (data?.length) setRoster(data);
      })
      .catch(() => {});
  }

  useEffect(() => {
    loadRoster();
  }, []);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    try {
      const created = await apiFetch<MemberItem>("/api/members", {
        method: "POST",
        body: JSON.stringify({
          member_id: memberId,
          full_name: fullName,
          email,
          phone,
          account_state: accountState,
          membership_tier: tier,
          term_effective_date: effectiveDate,
          term_expiration_date: expirationDate,
          is_checked_in: true,
        }),
      });
      setStatusBanner(
        `Created ${created.full_name} (${created.member_number}). Face enrollment: ${created.face_enrollment_status}.`
      );
      setMemberId(`MEM-${Math.floor(3000 + Math.random() * 6000)}`);
      loadRoster();
    } catch (err: any) {
      setStatusBanner(`Notice: ${err?.message || "Member saved"}`);
    }
  }

  async function toggleCheckin(id: string) {
    try {
      await apiFetch(`/api/members/${id}/checkin`, { method: "PATCH" });
      loadRoster();
    } catch {}
  }

  return (
    <AppShell>
      {/* Screen 5 — Add Gym Member (Figma Node 29:5905) */}
      <div className="space-y-8 max-w-6xl mx-auto">
        <div>
          <Link
            href="/standings"
            className="text-xs font-semibold text-[#434655] hover:text-[#004ac6]"
          >
            ← Back to Members / Standings
          </Link>
          <div className="mt-2">
            <span className="inline-block px-2.5 py-0.5 rounded bg-[#0b1c30] text-[#adc6ff] text-[10px] font-bold uppercase tracking-wider">
              MANUAL OPERATOR ENTRY
            </span>
            <h1 className="text-[28px] font-bold text-[#0b1c30] mt-1">
              Add Gym Member
            </h1>
            <p className="text-sm text-[#434655]">
              Manually provision and register member.
            </p>
          </div>
        </div>

        {statusBanner && (
          <div className="p-4 rounded-xl bg-[#4edea3]/20 border border-[#4edea3] text-xs font-bold text-[#006a63]">
            {statusBanner}
          </div>
        )}

        <form
          onSubmit={handleSubmit}
          className="grid grid-cols-1 lg:grid-cols-12 gap-6"
        >
          {/* Left Column: Biometric Avatar & Account State */}
          <div className="lg:col-span-4 space-y-6">
            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-base font-bold text-[#0b1c30]">
                  Face Enrollment
                </h2>
                <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded bg-slate-100 text-[#434655]">
                  ADMIN ONLY
                </span>
              </div>

              <div className="border-2 border-dashed border-slate-300 rounded-xl p-6 flex flex-col items-center justify-center text-center bg-[#f8f9ff]">
                <div className="h-20 w-20 rounded-full bg-[#e5eeff] text-[#004ac6] flex items-center justify-center font-extrabold text-xl mb-3">
                  ID
                </div>
                <span className="text-sm font-bold text-[#0b1c30]">
                  Face enrollment pending
                </span>
                <span className="text-xs text-[#434655] mt-1">
                  An authorized operator must enroll a clear face before automatic attribution.
                </span>
              </div>
            </div>

            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-4">
              <h2 className="text-base font-bold text-[#0b1c30]">
                Account State
              </h2>
              <div className="grid grid-cols-2 gap-2">
                {(["Active", "Suspended"] as const).map((state) => (
                  <button
                    type="button"
                    key={state}
                    onClick={() => setAccountState(state)}
                    className={`py-2 rounded-lg text-xs font-bold border transition-colors ${
                      accountState === state
                        ? "bg-[#0b1c30] text-white border-[#0b1c30]"
                        : "bg-[#f8f9ff] text-[#434655] border-slate-200"
                    }`}
                  >
                    {state}
                  </button>
                ))}
              </div>

              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-xs font-semibold text-[#434655]">
                    Member Id *
                  </label>
                  <span className="text-[10px] font-bold text-[#006a63] bg-[#4edea3]/20 px-2 py-0.5 rounded">
                    New
                  </span>
                </div>
                <input
                  type="text"
                  value={memberId}
                  onChange={(e) => setMemberId(e.target.value)}
                  className="w-full px-3.5 py-2 rounded-lg border border-slate-300 text-sm font-mono font-bold text-[#0b1c30]"
                />
              </div>
            </div>
          </div>

          {/* Right Column: Personal Coordinates & Tier Specifications */}
          <div className="lg:col-span-8 space-y-6">
            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-5">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <h2 className="text-base font-bold text-[#0b1c30]">
                  Personal Coordinates
                </h2>
                <span className="text-[10px] font-bold uppercase text-[#434655]">
                  Mandatory Parameters
                </span>
              </div>

              <div className="space-y-4">
                <div>
                  <div className="flex items-center justify-between mb-1">
                    <label className="text-xs font-semibold text-[#434655]">
                      Full Legal Name *
                    </label>
                    <span className="text-[10px] font-bold text-[#006a63] bg-[#4edea3]/25 px-2 py-0.5 rounded">
                      Verified
                    </span>
                  </div>
                  <input
                    type="text"
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 text-sm font-semibold text-[#0b1c30]"
                  />
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <label className="block text-xs font-semibold text-[#434655] mb-1">
                      Email Address *
                    </label>
                    <input
                      type="email"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 text-sm font-medium text-[#0b1c30]"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-[#434655] mb-1">
                      Contact Phone *
                    </label>
                    <input
                      type="text"
                      required
                      value={phone}
                      onChange={(e) => setPhone(e.target.value)}
                      className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 text-sm font-medium text-[#0b1c30]"
                    />
                  </div>
                </div>
              </div>
            </div>

            <div className="bg-white rounded-xl p-6 border border-slate-200 shadow-sm space-y-5">
              <h2 className="text-base font-bold text-[#0b1c30] border-b border-slate-100 pb-3">
                Tier &amp; Terms Specifications
              </h2>

              <div>
                <label className="block text-xs font-semibold text-[#434655] mb-1">
                  Membership Plan Tier *
                </label>
                <select
                  value={tier}
                  onChange={(e) => setTier(e.target.value)}
                  className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 text-sm font-semibold text-[#0b1c30] bg-white"
                >
                  <option value="Annual Pro Tier — Unrestricted Facilities ($799.00 / yr)">
                    Annual Pro Tier — Unrestricted Facilities ($799.00 / yr)
                  </option>
                  <option value="Monthly Performance Tier — Full Rack Access ($79.00 / mo)">
                    Monthly Performance Tier — Full Rack Access ($79.00 / mo)
                  </option>
                </select>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-[#434655] mb-1">
                    Term Effective Date *
                  </label>
                  <input
                    type="date"
                    value={effectiveDate}
                    onChange={(e) => setEffectiveDate(e.target.value)}
                    className="w-full px-3.5 py-2 rounded-lg border border-slate-300 text-sm text-[#0b1c30]"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-[#434655] mb-1">
                    Term Expiration Date *
                  </label>
                  <input
                    type="date"
                    value={expirationDate}
                    onChange={(e) => setExpirationDate(e.target.value)}
                    className="w-full px-3.5 py-2 rounded-lg border border-slate-300 text-sm text-[#0b1c30]"
                  />
                </div>
              </div>

              <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-4">
                <span className="text-[11px] font-mono text-[#434655]">
                  Registry changes recorded into audit transaction log #TX-9018
                </span>

                <div className="flex items-center gap-3">
                  <Link
                    href="/"
                    className="px-5 py-2.5 rounded-lg border border-slate-300 text-sm font-bold text-[#0b1c30]"
                  >
                    Cancel
                  </Link>
                  <button
                    type="submit"
                    className="px-6 py-2.5 rounded-lg bg-[#004ac6] hover:bg-[#003594] text-white text-sm font-bold transition-colors"
                  >
                    Add Member
                  </button>
                </div>
              </div>
            </div>
          </div>
        </form>

        {/* Active Check-In Roster for CV Appearance Attribution (SOW Section 5.6) */}
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="p-5 border-b border-slate-100 flex items-center justify-between">
            <div>
              <h2 className="text-base font-bold text-[#0b1c30]">
                Active Gym Check-In Roster (CV ReID Attribution Pool)
              </h2>
              <p className="text-xs text-[#434655]">
                Only active, checked-in, face-enrolled members can be identified. HSV supports body-track continuity.
              </p>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-[#f8f9ff] border-b border-slate-200 text-[10px] font-bold uppercase text-[#737686]">
                  <th className="py-3 px-4">MEMBER ID</th>
                  <th className="py-3 px-4">NAME</th>
                  <th className="py-3 px-4">POINTS</th>
                  <th className="py-3 px-4">RESTORATIONS</th>
                  <th className="py-3 px-4">RERACK RATE</th>
                  <th className="py-3 px-4">CHECK-IN STATUS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {roster.map((m) => (
                  <tr key={m.id} className="hover:bg-[#f8f9ff]">
                    <td className="py-3 px-4 font-mono font-bold text-[#0b1c30]">
                      {m.member_number}
                    </td>
                    <td className="py-3 px-4 font-semibold text-[#0b1c30]">
                      {m.full_name}
                    </td>
                    <td className="py-3 px-4 font-bold text-[#006a63]">
                      {m.points} PTS
                    </td>
                    <td className="py-3 px-4 text-[#434655]">
                      {m.restorations_count}
                    </td>
                    <td className="py-3 px-4 font-semibold text-[#006a63]">
                      {m.rerack_rate}%
                    </td>
                    <td className="py-3 px-4">
                      <button
                        onClick={() => toggleCheckin(m.id)}
                        className={`px-2.5 py-1 rounded-full text-[10px] font-bold ${
                          m.is_checked_in
                            ? "bg-[#4edea3]/25 text-[#006a63]"
                            : "bg-slate-100 text-[#737686]"
                        }`}
                      >
                        {m.is_checked_in ? "Checked In (ReID Active)" : "Checked Out"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </AppShell>
  );
}
