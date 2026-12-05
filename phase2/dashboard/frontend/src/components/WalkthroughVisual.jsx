import { useState } from "react";
import { Icon } from "./ui";

const splits = [
  ["Fitting", 990, "Models learn their parameters here."],
  ["Development", 242, "Explore settings and select the policy."],
  ["Calibration", 528, "Choose thresholds after the procedure is frozen."],
  ["Test", 440, "Measure the frozen procedure’s performance."],
];
const readings = ["N", "P", "K", "Temp.", "Humidity", "pH", "Rain"];
const findings = {
  "04": {
    title: "Handling noisy readings",
    unit: "Macro F1",
    caption: "Final noisy-input average across the declared positive-noise conditions.",
    rows: [["M4 · Diagonal", .8171], ["M7 · Full covariance", .8119], ["M8 · Noise-aware", .9213]],
    format: (value) => value.toFixed(4),
  },
  "06": {
    title: "Coverage and candidate count",
    unit: "Mean set size",
    caption: "Final matched conditions at a 95% target. Smaller sets retain fewer crop options.",
    rows: [["M4 · Global", 3.441, "95.81% coverage"], ["M8 · Global", 2.477, "95.73% coverage"]],
    format: (value) => value.toFixed(3),
  },
  "09": {
    title: "What does lower cost buy?",
    unit: "Mean cost",
    caption: "Final noisy scenario, schedule B, budget 11. Costs are synthetic units.",
    rows: [["No acquisition", 0, "85.08% accuracy"], ["A8 · Cost-aware", .354, "90.00% accuracy"], ["A6 · Entropy", 1.086, "96.14% accuracy"]],
    format: (value) => value.toFixed(3),
  },
};

function Findings({ stage }) {
  const data = findings[stage];
  const [selected, select] = useState(data.rows.length - 1);
  const maximum = Math.max(...data.rows.map((row) => row[1]));
  return (
    <div className="story-viz measured-viz">
      <div className="viz-heading"><span>Measured result</span><h3>{data.title}</h3></div>
      <span className="viz-axis">{data.unit}</span>
      <div className="viz-bars">
        {data.rows.map(([label, value, detail], index) => (
          <button key={label} className={selected === index ? "viz-bar selected" : "viz-bar"}
            aria-pressed={selected === index} onClick={() => select(index)}>
            <span>{label}</span><b>{data.format(value)}</b>
            <i className="viz-bar-track"><i style={{ "--bar-value": value / maximum }} /></i>
            {detail && <small>{detail}</small>}
          </button>
        ))}
      </div>
      <p className="viz-caption">{data.caption}</p>
    </div>
  );
}

function Dataset() {
  const [selected, select] = useState(0);
  return (
    <div className="story-viz">
      <div className="viz-heading"><span>Explore the split</span><h3>One dataset, four roles</h3></div>
      <div className="split-total"><strong>2,200</strong><span>original records</span></div>
      <div className="split-ribbon" aria-label="Dataset partitions">
        {splits.map(([label, count], index) => (
          <button key={label} style={{ flex: count }} className={"split-segment split-" + index}
            aria-label={label + ", " + count + " records"} aria-pressed={selected === index} onClick={() => select(index)} />
        ))}
      </div>
      <div className="split-legend">
        {splits.map(([label, count], index) => (
          <button key={label} onClick={() => select(index)} aria-pressed={selected === index}>
            <i className={"split-" + index} /><span>{label}</span><b>{count}</b>
          </button>
        ))}
      </div>
      <p className="viz-response" key={selected} aria-live="polite">{splits[selected][2]}</p>
    </div>
  );
}

function Corruption() {
  const [missing, setMissing] = useState(false);
  const [noise, setNoise] = useState(false);
  return (
    <div className="story-viz">
      <div className="viz-heading"><span>Illustrative readings</span><h3>What happens to the inputs?</h3></div>
      <div className="viz-options" role="group" aria-label="Illustrative corruption">
        <button aria-pressed={missing} onClick={() => setMissing(!missing)}>Hide soil readings</button>
        <button aria-pressed={noise} onClick={() => setNoise(!noise)}>Add measurement noise</button>
      </div>
      <div className={"signal-readings " + (noise ? "with-noise" : "")}>
        {readings.map((label, index) => {
          const hidden = missing && [0, 1, 2, 5].includes(index);
          return <div key={label} className={hidden ? "signal hidden-reading" : "signal"}>
            <span>{label}</span>
            <div className="signal-line" aria-hidden="true">
              {[.4, .7, .5, .9, .6, .8, .45].map((height, bar) => (
                <i key={bar} style={{ "--signal-height": height, "--noise-offset": ((bar + index) % 3 - 1) * 5 + "px" }} />
              ))}
            </div>
            <small>{hidden ? "Hidden" : noise ? "Noisy" : "Observed"}</small>
          </div>;
        })}
      </div>
      <p className="viz-caption">These shapes illustrate available information. Live simulations use the actual development records in Crop Explorer.</p>
    </div>
  );
}

function CropSet() {
  const [threshold, setThreshold] = useState(.7);
  const crops = [["Rice", .62], ["Maize", .26], ["Cotton", .12]];
  const included = crops.filter(([, probability]) => 1 - probability <= threshold).length;
  return (
    <div className="story-viz">
      <div className="viz-heading"><span>Illustrative probabilities</span><h3>A cutoff becomes a crop set</h3></div>
      <label className="viz-slider">Score cutoff <b>{threshold.toFixed(2)}</b>
        <input aria-label="Illustrative score cutoff" type="range" min="0" max="1" step=".01"
          value={threshold} onChange={(event) => setThreshold(+event.target.value)} />
      </label>
      <div className="set-candidates">
        {crops.map(([crop, probability]) => {
          const inSet = 1 - probability <= threshold;
          return <div key={crop} className={inSet ? "set-candidate included" : "set-candidate"}>
            <Icon name="leaf" /><strong>{crop}</strong><span>Score {(1 - probability).toFixed(2)}</span><b>{inSet ? "Included" : "Outside"}</b>
          </div>;
        })}
      </div>
      <p className="viz-response" aria-live="polite">{included === 0 ? "The set is empty at this cutoff." : included + (included === 1 ? " crop enters the set." : " crops enter the set.")}</p>
      <p className="viz-caption">In the research, calibration data select this cutoff. Move it here to see how the rule works.</p>
    </div>
  );
}

const conceptSteps = [
  ["Weather", "Observe temperature, humidity and rainfall.", "leaf"],
  ["Candidate crops", "Use the readings to estimate which crops remain plausible.", "nodes"],
  ["Next measurement", "Estimate whether an affordable soil test could improve the crop set.", "lab"],
];
function DecisionLoop({ acquisition = false }) {
  const [step, select] = useState(0);
  const steps = acquisition ? [
    ["Start with weather", "Only weather readings are available. Soil readings remain hidden.", "leaf"],
    ["Compare soil tests", "Sample possible readings and estimate set-loss reduction per unit cost.", "lab"],
    ["Buy and reveal", "Pay for the chosen test, reveal its reading, and update the crop set.", "nodes"],
    ["Continue or stop", "Check expected utility, confidence, budget and affordability again.", "chart"],
  ] : conceptSteps;
  return (
    <div className="story-viz loop-viz">
      <div className="viz-heading"><span>{acquisition ? "Illustrated decision loop" : "The project in one view"}</span><h3>{acquisition ? "Every purchase has a purpose" : "Readings become decisions"}</h3></div>
      <div className="loop-stops" role="group" aria-label="Decision steps">
        {steps.map(([label, , icon], index) => (
          <button key={label} aria-pressed={step === index} className={step === index ? "active" : ""} onClick={() => select(index)}>
            <Icon name={icon} /><span>{label}</span>
          </button>
        ))}
      </div>
      <div className="loop-explanation" key={step} aria-live="polite">
        <span className="loop-step">Step {step + 1} of {steps.length}</span>
        <h4>{steps[step][0]}</h4><p>{steps[step][1]}</p>
      </div>
      <button className="viz-next" onClick={() => select((step + 1) % steps.length)}>
        {step === steps.length - 1 ? "Start again" : "Follow the next step"} <Icon name="arrow" />
      </button>
    </div>
  );
}

function Freeze() {
  const [step, select] = useState(0);
  const steps = [
    ["Freeze the procedure", "Save source, model, policy and configuration hashes."],
    ["Calibrate terminal sets", "Use 528 independent calibration records after freezing."],
    ["Evaluate on test records", "Report outcomes on 440 test records with the same frozen procedure."],
  ];
  return (
    <div className="story-viz">
      <div className="viz-heading"><span>Information flow</span><h3>Each role has its own moment</h3></div>
      <div className="freeze-stages">
        {steps.map(([label], index) => <button key={label} aria-pressed={step === index}
          className={index <= step ? "unlocked" : ""} onClick={() => select(index)}>
          <span>{index + 1}</span><strong>{label}</strong><i aria-hidden="true">{index <= step ? "✓" : "·"}</i>
        </button>)}
      </div>
      <p className="viz-response" key={step} aria-live="polite">{steps[step][1]}</p>
      <p className="viz-caption">Final calibration changes the terminal thresholds. Acquisition decisions follow the frozen policy.</p>
    </div>
  );
}

export default function WalkthroughVisual({ stage }) {
  if (findings[stage]) return <Findings stage={stage} />;
  if (stage === "02") return <Dataset />;
  if (stage === "03") return <Corruption />;
  if (stage === "05") return <CropSet />;
  if (stage === "08") return <Freeze />;
  return <DecisionLoop acquisition={stage === "07"} />;
}
