export const pct = (n) => (n * 100).toFixed(2) + "%";
export const num = (n, k = 3) => Number(n).toFixed(k);
export const featureLabels = {
  N: "Nitrogen",
  P: "Phosphorus",
  K: "Potassium",
  temperature: "Temperature",
  humidity: "Humidity",
  ph: "pH",
  rainfall: "Rainfall",
};
export const short = (s) =>
  s
    ?.replace("M4_GNB_marginal", "M4 · Diagonal")
    .replace("M7_full_marginal", "M7 · Full covariance")
    .replace("M8_noise_aware", "M8 · Noise-aware");
export const policyNames = [
  "Full acquisition",
  "No acquisition",
  "Random",
  "Cheapest first",
  "Fixed order",
  "Static subset",
  "Entropy",
  "Unweighted conformal",
  "Proposed A8",
];
