import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "JMR Training & Regime Comparison Dashboard",
  description:
    "Live & historical regime comparison workbench for JMR heterogeneity R² and marginal calibration runs.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="antialiased selection:bg-blue-500/20">{children}</body>
    </html>
  );
}
