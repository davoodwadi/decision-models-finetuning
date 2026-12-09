// CVD-safe categorical palettes validated against light and dark chart surfaces.
// Order matches the 6 priority regimes in 01-het-r2-loss-ablation-k1234.ipynb, plus 2 overflow slots.
export const SERIES_PALETTE_LIGHT = [
  "#257de0", // Cobalt
  "#f47230", // Vermilion
  "#00b894", // Teal
  "#d99100", // Ochre (slightly darkened for crisp light-mode line contrast)
  "#d65a96", // Rose
  "#008a17", // Forest
  "#6c5ce7", // Indigo
  "#57606f", // Slate
] as const;

export const SERIES_PALETTE_DARK = [
  "#5ea2ff",
  "#ff8c52",
  "#2fd4b1",
  "#f6c042",
  "#f490be",
  "#38c156",
  "#9b8cff",
  "#a4b0be",
] as const;

export const MAX_COMPARE_RUNS = 8;

export function colorForSlot(slot: number, dark: boolean): string {
  const palette = dark ? SERIES_PALETTE_DARK : SERIES_PALETTE_LIGHT;
  return palette[slot % palette.length];
}
