import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ALL Rack — AI-Powered Gym Compliance & Reward Platform (Web MVP)",
  description:
    "Three-Camera Computer Vision Gym Equipment Compliance, Attribution, Rule Engine & Operational ROI Platform",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="antialiased" suppressHydrationWarning>
        {children}
      </body>
    </html>
  );
}
