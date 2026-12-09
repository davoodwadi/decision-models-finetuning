import type { Metadata } from "next";
import { cookies } from "next/headers";

import { PREFS_COOKIE, prefsCookieWantsDark } from "@/lib/prefs";
import "./globals.css";

export const metadata: Metadata = {
  title: "JMR Training & Regime Comparison Dashboard",
  description:
    "Live & historical regime comparison workbench for JMR heterogeneity R² and marginal calibration runs.",
};

export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  const dark = prefsCookieWantsDark((await cookies()).get(PREFS_COOKIE)?.value);
  return (
    // Apply saved dark mode on the server so a reload does not flash the light theme first
    <html lang="en" className={dark ? "dark" : undefined} suppressHydrationWarning>
      <body className="antialiased selection:bg-blue-500/20">{children}</body>
    </html>
  );
}
