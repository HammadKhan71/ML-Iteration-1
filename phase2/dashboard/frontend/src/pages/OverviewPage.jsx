import { useEffect, useState } from "react";
import { useDashboard } from "../DashboardContext";
import { Icon, SetView } from "../components/ui";
import { api } from "../lib/api";
import { pct, num } from "../lib/format";

const weather = ["temperature", "humidity", "rainfall"];
const readingGroups = [
  { label: "Weather", readings: [["temperature", "Temp."], ["humidity", "Humidity"], ["rainfall", "Rainfall"]] },
  { label: "Soil", readings: [["N", "N"], ["P", "P"], ["K", "K"], ["ph", "pH"]] },
];

function FieldPreview({ onExplore }) {
  const { meta } = useDashboard();
  const [mode, setMode] = useState("all");
  const [samples, setSamples] = useState({});
  const [issue, setIssue] = useState("");
  const [attempt, retry] = useState(0);
  const result = samples[mode];
  const count = mode === "all" ? meta.features.length : weather.length;

  useEffect(() => {
    if (result) return;
    let active = true;
    api("infer", {
      row_id: meta.records[0],
      model_id: "M8_noise_aware",
      observed: mode === "all" ? meta.features : weather,
    }).then((data) => {
      if (active) setSamples((previous) => ({ ...previous, [mode]: data }));
    }).catch(() => {
      if (active) setIssue("Could not load this example.");
    });
    return () => { active = false; };
  }, [meta, mode, result, attempt]);

  return (
    <section className="field-preview" aria-labelledby="preview-title">
      <h2 id="preview-title">Try a saved example</h2>
      <div className="preview-body">
        <div className="preview-toolbar">
          <div className="mode-switch" role="group" aria-label="Readings in the live example">
            {[["all", "All readings"], ["weather", "Weather only"]].map(([value, label]) => (
              <button key={value} aria-pressed={mode === value}
                className={mode === value ? "selected" : ""}
                onClick={() => {
                  if (mode === value) return;
                  setIssue("");
                  setMode(value);
                }}>
                {label}
              </button>
            ))}
          </div>
          <span className="reading-count">{count} of {meta.features.length} readings</span>
        </div>
        <div className="preview-readings">
          {readingGroups.map(({ label, readings }) => (
            <div className="preview-reading-group" key={label}>
              <span>{label}</span>
              <ul aria-label={label + " readings"}>
                {readings.map(([feature, name], index) => {
                  const available = mode === "all" || weather.includes(feature);
                  return (
                    <li key={feature} className={available ? "is-available" : ""} style={{ "--reading-order": index }}>
                      <span className="reading-mark" aria-hidden="true" />
                      {name}
                      <span className="sr-only">{available ? " available" : " hidden"}</span>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
        <div className="preview-result" aria-live="polite" aria-busy={!result && !issue}>
          {result ? (
            <div className="preview-output" key={mode}>
              <div>
                <span>Top-scoring crop</span>
                <strong>{result.prediction}</strong>
                <span className="preview-score">{pct(result.probabilities[result.prediction])} model probability</span>
              </div>
              <div>
                <span>Crop set</span>
                {result.set_size ? <SetView labels={result.set} /> : <strong className="no-candidate">None meet the cutoff</strong>}
              </div>
            </div>
          ) : issue ? (
            <p>{issue} <button className="text-button" onClick={() => { setIssue(""); retry(attempt + 1); }}>Retry</button></p>
          ) : <p>Checking which crops fit these readings…</p>}
        </div>
        <button className="text-button preview-link" onClick={() => onExplore(mode)}>Explore these readings <Icon name="arrow" /></button>
      </div>
    </section>
  );
}

export default function OverviewPage() {
  const { meta, tables, setTab, setObserved, setNoise, setRate, setShift, setMethod, setModel, setTarget, setRecord, setSeed, setExplorerView } = useDashboard();
  const reliability = tables.B.find((row) => row.model === "M8_noise_aware" && row.method === "global");
  const openExample = (mode) => {
    setRecord(meta.records[0]);
    setModel("M8_noise_aware");
    setSeed(42);
    setMethod("global");
    setTarget(90);
    setObserved(mode === "all" ? meta.features : weather);
    setNoise(0);
    setRate(0);
    setShift("");
    setExplorerView("simple");
    setTab("Crop Explorer");
  };
  return (
    <div className="home-page">
      <section className="home-masthead">
        <div className="home-hero">
          <div className="home-copy">
            <h1>Which crops fit your readings?</h1>
            <p>Explore crop recommendations with missing soil or weather readings. See whether another soil test could narrow the list.</p>
            <div className="home-actions">
              <button className="button" onClick={() => openExample("all")}>Open Crop Explorer</button>
              <button className="text-button" onClick={() => setTab("Project Walkthrough")}>How it works</button>
            </div>
          </div>
          <FieldPreview onExplore={openExample} />
        </div>
      </section>
      <section className="home-evidence" aria-labelledby="evidence-title">
        <div>
          <h2 id="evidence-title">Final benchmark</h2>
          <p>Noise-aware model at a 95% coverage target.</p>
          <button className="text-button" onClick={() => setTab("Experiments")}>View results</button>
        </div>
        <dl>
          <div><dt>Coverage</dt><dd>{pct(reliability.final_coverage)}</dd></div>
          <div><dt>Average crop set size</dt><dd>{num(reliability.mean_set_size, 2)}</dd></div>
          <div><dt>Unique test records</dt><dd>{meta.completion.unique_test_records}</dd></div>
        </dl>
      </section>
    </div>
  );
}
