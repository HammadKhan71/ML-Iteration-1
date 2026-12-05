import { useEffect, useState } from "react";
import { pct, num, featureLabels } from "../lib/format";
export function Icon({ name }) {
  const paths = {
    leaf: "M20 4C9 3 3 8 6 15c4 7 14 2 14-11ZM6 20 16 9",
    grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    lab: "M9 3h6M10 3v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M8 14h8",
    nodes:
      "M12 4v5M4 17l5-5m6 0 5 5M9 9h6v6H9zM10 1h4v4h-4zM1 17h5v5H1zM18 17h5v5h-5z",
    chart: "M4 3v17h17M8 16v-5m5 5V7m5 9V3",
    arrow: "M4 12h16m-6-6 6 6-6 6",
    play: "m8 4 12 8-12 8Z",
  };
  return (
    <svg
      aria-hidden="true"
      viewBox="0 0 24 24"
      width="20"
      height="20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name] || paths.leaf} />
    </svg>
  );
}
export function Metric({ label, value, detail }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}
export function Panel({ title, tag, children, className = "" }) {
  return (
    <section className={"panel " + className}>
      <div className="panel-head">
        <h3>{title}</h3>
        {tag && <span className="tag">{tag}</span>}
      </div>
      {children}
    </section>
  );
}
export function Select({ label, value, onChange, options }) {
  return (
    <label className="control">
      {label}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {options.map((o) => (
          <option value={o.value ?? o} key={o.value ?? o}>
            {o.label ?? o}
          </option>
        ))}
      </select>
    </label>
  );
}
export function Slider({
  label,
  value,
  onChange,
  min = 0,
  max = 1,
  step = 0.05,
}) {
  return (
    <label className="control range">
      {label}
      <b>{label.startsWith("Chance") ? pct(value) : value}</b>
      <input
        aria-label={label}
        type="range"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => onChange(+e.target.value)}
      />
    </label>
  );
}
export function Table({ rows, columns }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c.key}>
                  {c.format ? c.format(r[c.key]) : String(r[c.key] ?? "—")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
export function Probability({ data }) {
  if (!data) return null;
  return (
    <div className="probabilities">
      {Object.entries(data)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 8)
        .map(([k, v]) => (
          <div className="prob-row" key={k}>
            <span>{k}</span>
            <div>
              <i style={{ width: v * 100 + "%" }} />
            </div>
            <b>{pct(v)}</b>
          </div>
        ))}
    </div>
  );
}
export function SetView({ labels = [] }) {
  return (
    <div className="set-view">
      {labels.length ? (
        labels.map((x) => (
          <span className="crop" key={x}>
            <Icon name="leaf" />
            {x}
          </span>
        ))
      ) : (
        <span className="empty">No crops in the set</span>
      )}
    </div>
  );
}
const stopLabels = {
  all_available_measurements_acquired: "All soil readings are available",
  budget_exhausted: "The budget is spent",
  no_affordable_measurements: "No more tests fit the budget",
  confidence_reached: "The top crop reached the confidence cutoff",
  no_positive_expected_utility: "No remaining test is expected to improve the crop set enough",
  no_acquisition: "This policy buys no readings",
  full_complete: "All planned soil tests are complete",
  full_unaffordable: "The remaining tests exceed the budget",
  static_complete: "The planned tests are complete",
  planned_acquisition_unaffordable: "The next planned test exceeds the budget",
  provisional_singleton: "Only one crop remains in the set",
};

export function Trace({ trace, classes = [] }) {
  const [step, setStep] = useState(0),
    [playing, play] = useState(false);
  useEffect(() => {
    setStep(0);
    play(false);
  }, [trace]);
  useEffect(() => {
    if (!playing) return;
    const id = setTimeout(() => {
      const next = step + 1;
      setStep(next);
      if (next >= trace.steps.length - 1) play(false);
    }, 1150);
    return () => clearTimeout(id);
  }, [playing, step, trace]);
  if (!trace) return null;
  const s = trace.steps[Math.min(step, trace.steps.length - 1)],
    p = s.updated_prediction;
  return (
    <div className="trace">
      <p className="muted">
        {trace.metadata.live ? "Live" : "Recorded"} {trace.policy} · row {trace.metadata.row_id} ·{" "}
        {trace.metadata.scenario} · budget {trace.metadata.budget} · seed{" "}
        {trace.seed}
      </p>
      <div className="trace-controls">
        <button className="button small" disabled={trace.steps.length < 2} onClick={() => {
          if (!playing && step === trace.steps.length - 1) setStep(0);
          play(!playing);
        }}>
          {playing ? "Pause" : "Play decisions"}
        </button>
        <div className="trace-scrubber">
          <input
            aria-label="Replay step"
            aria-valuetext={`Step ${step + 1} of ${trace.steps.length}`}
            type="range"
            min="0"
            max={trace.steps.length - 1}
            value={step}
            disabled={trace.steps.length < 2}
            onChange={(e) => {
              play(false);
              setStep(+e.target.value);
            }}
          />
          <span aria-hidden="true" className="trace-track">
            <span style={{ "--trace-progress": step / Math.max(trace.steps.length - 1, 1) }} />
          </span>
        </div>
        <span>
          Step {step + 1}/{trace.steps.length}
        </span>
      </div>
      <div className="step-cards">
        {trace.steps.map((x, i) => (
          <button
            key={i}
            className={step === i ? "step selected" : "step"}
            aria-current={step === i ? "step" : undefined}
            onClick={() => { play(false); setStep(i); }}
          >
            <small>Step {i + 1}</small>
            <b>{featureLabels[x.action] || x.action || "Stop"}</b>
            <span>
              {x.purchase
                ? "+" +
                  num(x.purchase.cost ?? x.purchase.acquisition_cost ?? 0, 2)
                : stopLabels[x.stop_reason] || x.stop_reason?.replaceAll("_", " ")}
            </span>
          </button>
        ))}
      </div>
      <div className="trace-detail result-reveal" key={step}>
        <div>
          <div className="eyebrow">PROVISIONAL SET AFTER THIS STEP</div>
          <SetView labels={p.set} />
          <p>
            {s.action
              ? "Purchased " + (featureLabels[s.action] || s.action) + "."
              : stopLabels[s.stop_reason] || s.stop_reason?.replaceAll("_", " ")}
          </p>
          <div className="sensor-row">
            {s.updated_state.mask.map((x, i) => (
              <span
                className={x ? `sensor observed${s.state.mask[i] ? "" : " just-revealed"}` : "sensor"}
                key={i}
              >
                {["N", "P", "K", "Temp", "Humidity", "pH", "Rain"][i]}
                {x && !s.state.mask[i] && <span className="sr-only"> newly measured</span>}
                <b>
                  {x ? num(s.updated_state.observed_values[i], 1) : "hidden"}
                </b>
              </span>
            ))}
          </div>
        </div>
        <Probability
          data={Object.fromEntries(
            Array.isArray(p.probabilities)
              ? p.probabilities.map((v, i) => [classes[i] ?? i, v])
              : Object.entries(p.probabilities),
          )}
        />
      </div>
      {s.candidates?.length > 0 && (
        <details>
          <summary>Candidate utilities and expected losses</summary>
          <pre>{JSON.stringify(s.candidates, null, 2)}</pre>
        </details>
      )}
    </div>
  );
}
