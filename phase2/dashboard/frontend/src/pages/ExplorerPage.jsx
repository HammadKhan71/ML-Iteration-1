import { useDashboard } from "../DashboardContext";
import { Icon, Panel, Select, Slider, Table, Probability, SetView } from "../components/ui";
import { featureLabels, pct, num, short } from "../lib/format";
import ModelControls from "../components/ModelControls";

const weather = ["temperature", "humidity", "rainfall"];

export default function ExplorerPage() {
  const {
    meta, busy, model, method, setMethod, target, setTarget, observed,
    setObserved, noise, setNoise, rate, setRate, mechanism, setMechanism,
    shift, setShift, prediction, labRows, explorerView, setExplorerView,
    inference, compare, setTab,
  } = useDashboard();
  const comparing = explorerView === "compare";
  const presets = [
    { name: "All readings", features: meta.features, noise: 0, rate: 0 },
    { name: "Weather only", features: weather, noise: 0, rate: 0 },
    { name: "Missing + noisy", features: meta.features, noise: 0.2, rate: 0.3 },
  ];

  return (
    <>
      <div className="page-title">
        <div>
          <h1>Crop Explorer</h1>
          <p>Choose which soil and weather readings are available, then see which crops the model considers plausible.</p>
        </div>
      </div>
      <div className="workbench">
        <Panel title="Set up your example" className="controls">
          <fieldset className="bench-inputs" disabled={busy} aria-label="Crop example settings">
            <ModelControls />
            <div className="control">
              <span>Start with a preset</span>
              <div className="preset-buttons" role="group" aria-label="Reading presets">
                {presets.map((preset) => {
                  const active = noise === preset.noise && rate === preset.rate && !shift &&
                    observed.length === preset.features.length && preset.features.every((feature) => observed.includes(feature)) &&
                    (rate === 0 || mechanism === "MCAR");
                  return (
                    <button key={preset.name} aria-pressed={active}
                      onClick={() => {
                        setObserved(preset.features);
                        setNoise(preset.noise);
                        setRate(preset.rate);
                        setShift("");
                        setMechanism("MCAR");
                      }}>
                      {preset.name}
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="control">
              <div className="readings-label"><span>Available readings</span><b>{observed.length} of {meta.features.length}</b></div>
              <div className="feature-switches" role="group" aria-label="Available readings">
                {meta.features.map((feature) => (
                  <button
                    className={observed.includes(feature) ? "on" : ""}
                    aria-pressed={observed.includes(feature)}
                    key={feature}
                    onClick={() => setObserved(observed.includes(feature)
                      ? observed.filter((value) => value !== feature)
                      : [...observed, feature])}
                  >
                    {featureLabels[feature]}
                  </button>
                ))}
              </div>
            </div>
            <button className="button wide" disabled={busy} onClick={comparing ? compare : inference}>
              {busy ? "Running…" : comparing ? "Compare trained models" : "Find candidate crops"}
              <Icon name="arrow" />
            </button>
            <details className="advanced-settings">
              <summary>Simulation and model comparison</summary>
              <div className="mode-switch" role="group" aria-label="Explorer mode">
                <button aria-pressed={!comparing} className={!comparing ? "selected" : ""}
                  onClick={() => setExplorerView("simple")}>Recommend crops</button>
                <button aria-pressed={comparing} className={comparing ? "selected" : ""}
                  onClick={() => setExplorerView("compare")}>Compare models</button>
              </div>
              <Slider label="Chance a reading is missing" value={rate} onChange={setRate} />
              <Slider label="Measurement noise (relative)" value={noise} onChange={setNoise} max={0.5} />
              <Select label="Target coverage (%)" value={target} onChange={(value) => setTarget(+value)} options={[80, 90, 95, 99]} />
              <small>Coverage is the share of cases where the set contains the correct crop.</small>
              <Select label="Missingness mechanism" value={mechanism} onChange={setMechanism} options={["MCAR", "MAR", "MNAR"]} />
              <Select label="Synthetic climate perturbation" value={shift} onChange={setShift}
                options={[
                  { value: "", label: "None" },
                  { value: "temperature_plus_2C", label: "Temperature +2°C" },
                  { value: "temperature_plus_4C", label: "Temperature +4°C" },
                  { value: "humidity_minus_10pp", label: "Humidity −10 points" },
                  { value: "rainfall_minus_20pct", label: "Rainfall −20%" },
                ]} />
              <Select label="Uncertainty method" value={method} onChange={setMethod} options={["global", "mondrian"]} />
              <small>MCAR removes readings at random. MAR uses observed values and MNAR can depend on hidden values. Mondrian groups cases by how many readings are available.</small>
            </details>
          </fieldset>
        </Panel>
        <div className="bench-results" aria-busy={busy}>
          <Panel title="Candidate crops" tag="Live example">
            {prediction ? (
              <div className="result-reveal">
                <div className="reading-summary" role="status">
                  <div><span>Top-scoring crop</span><strong>{prediction.prediction}</strong></div>
                  <div><span>Readings used</span><strong>{prediction.mask.filter(Boolean).length} / {meta.features.length}</strong></div>
                </div>
                <SetView labels={prediction.set} />
                <p>{prediction.set_size === 0
                  ? "No crop met the set's threshold in this run."
                  : prediction.set_size === 1
                    ? "One crop met the set’s threshold in this run."
                    : `${prediction.set_size} crops met the set’s threshold in this run.`}</p>
                <details>
                  <summary>See the readings used</summary>
                  <div className="sensor-row">
                    {meta.features.map((feature, index) => (
                      <span key={feature} className={prediction.mask[index] ? "sensor observed" : "sensor"}>
                        {featureLabels[feature]} <b>{prediction.mask[index] ? num(prediction.values[index], 1) : "Missing"}</b>
                      </span>
                    ))}
                  </div>
                </details>
              </div>
            ) : (
              <div className="blank-state" role="status">
                <Icon name="leaf" />
                <h3>{busy ? "Checking the readings…" : "Start with the selected example"}</h3>
                <p>Click Find candidate crops. Then try Weather only and run it again to see what changes.</p>
              </div>
            )}
          </Panel>
          {prediction && (
            <Panel title="How the model ranked the crops" tag={short(model)}>
              <Probability data={prediction.probabilities} />
              <details>
                <summary>All 22 scores and calibration details</summary>
                <p>Threshold q = {String(prediction.threshold)}. Crops enter the set when 1 − probability is at or below q.</p>
                <Table rows={Object.entries(prediction.probabilities).map(([crop, p]) => ({
                  crop, p, score: 1 - p, included: prediction.set.includes(crop),
                })).sort((a, b) => b.p - a.p)} columns={[
                  { key: "crop", label: "Crop" },
                  { key: "p", label: "Probability", format: pct },
                  { key: "score", label: "Score", format: (value) => num(value, 4) },
                  { key: "included", label: "In set", format: (value) => value ? "Yes" : "—" },
                ]} />
                <details>
                  <summary>Threshold support and provenance</summary>
                  <pre>{JSON.stringify({ thresholds: prediction.thresholds, provenance: prediction.provenance }, null, 2)}</pre>
                </details>
              </details>
            </Panel>
          )}
          {comparing && labRows.length > 0 && (
            <Panel title="Model comparison" tag="Same readings">
              <Table rows={labRows} columns={[
                { key: "model", label: "Model", format: short },
                { key: "prediction", label: "Crop" },
                { key: "confidence", label: "Top probability", format: pct },
                { key: "size", label: "Set size" },
                { key: "correct", label: "Correct*", format: (value) => value ? "Yes" : "No" },
              ]} />
              <small>*The saved crop label is used after inference to check the prediction.</small>
            </Panel>
          )}
          <div className="disclosure">Live crop sets use thresholds calibrated on clean development data. Missing or noisy inputs can change how often the set includes the correct crop.</div>
          <button className="text-button next-tool" onClick={() => setTab("Acquisition Simulator")}>
            See which soil test to buy next <Icon name="arrow" />
          </button>
        </div>
      </div>
    </>
  );
}
