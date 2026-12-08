const twoDecimals = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 2, maximumFractionDigits: 2,
});
const integers = new Intl.NumberFormat("en-US");
const percentages = new Intl.NumberFormat("en-US", {
  style: "percent", maximumFractionDigits: 1, minimumFractionDigits: 1,
});

export const count = (value: number) => integers.format(value);
export const decimal = (value: number) => twoDecimals.format(value);
export const percent = (value: number) => percentages.format(value);
export function riskColor(value: number) {
  const risk = Math.max(0, Math.min(1, value));
  // Interpolate from amber (#ffb86b) to coral (#ff6278).
  return `rgb(255, ${Math.round(184 - 86 * risk)}, ${Math.round(107 + 13 * risk)})`;
}
export const meanAndStd = (mean: number, std: number | null) =>
  std === null ? decimal(mean) : `${decimal(mean)} ± ${decimal(std)}`;
export const timestamp = (value: number) =>
  new Date(value * 1000).toISOString().slice(0, 19).replace("T", " ");

const models: Record<string, string> = {
  multi_pna_eu: "Multi-PNA+EU",
  mega_pna: "MEGA-PNA",
  mega_pna_ens: "MEGA-PNA ensemble",
  gbt_baseline: "GBT baseline",
};

export const modelName = (key: string) => models[key] ?? key;
export const metricModelName = (key: string, seeds: number) =>
  key === "mega_pna_ens" ? `MEGA-PNA ensemble (mean of ${seeds} seeds)` : modelName(key);

export function publishedLink(model: string): string | undefined {
  if (model === "multi_pna_eu") return "https://arxiv.org/abs/2306.11586";
  if (model === "mega_pna") return "https://arxiv.org/abs/2412.00241";
}
