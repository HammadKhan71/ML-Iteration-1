import { useDashboard } from "../DashboardContext";
import {
  Icon,
  Panel,
  Select,
  Slider,
  Table,
  Probability,
  SetView,
} from "../components/ui";
import { pct, num, short } from "../lib/format";
import ModelControls from "../components/ModelControls";
export default function ExplorerPage() {
  const {
    meta,
    busy,
    model,
    method,
    setMethod,
    target,
    setTarget,
    observed,
    setObserved,
    noise,
    setNoise,
    rate,
    setRate,
    mechanism,
    setMechanism,
    shift,
    setShift,
    prediction,
    predict,
    labRows,
    explorerView,
    setExplorerView,
    inference,
    compare,
  } = useDashboard();
  return (
    <>
      <div className="page-title">
        <div>
          <span className="eyebrow">LIVE DEVELOPMENT DEMONSTRATION</span>
          <h1>{"Explore your crop candidates."}</h1>
          <p>
            {
              "Choose an example, decide which measurements are available, and see which crops remain plausible."
            }
          </p>
        </div>
        <span className="pill">PROVISIONAL LIVE SETS</span>
      </div>
      <div className="task-guide">
        <span>
          <b>1</b> Pick an example
        </span>
        <span>
          <b>2</b> Choose available readings
        </span>
        <span>
          <b>3</b> Find candidate crops
        </span>
      </div>
      <div className="workbench">
        <Panel
          title="Try an example"
          tag="DEVELOPMENT ONLY"
          className="controls"
        >
          <div className="mode-switch" role="group" aria-label="Explorer mode">
            <button
              aria-pressed={explorerView === "simple"}
              className={explorerView === "simple" ? "selected" : ""}
              onClick={() => setExplorerView("simple")}
            >
              Recommend crops
            </button>
            <button
              aria-pressed={explorerView === "compare"}
              className={explorerView === "compare" ? "selected" : ""}
              onClick={() => setExplorerView("compare")}
            >
              Compare models
            </button>
          </div>
          <ModelControls />
          <div className="preset-buttons">
            <button
              onClick={() => {
                setObserved(meta.features);
                setNoise(0);
                setRate(0);
                setShift("");
              }}
            >
              All measurements
            </button>
            <button
              onClick={() => {
                setObserved(["temperature", "humidity", "rainfall"]);
                setNoise(0.1);
                setRate(0);
              }}
            >
              Weather only
            </button>
            <button
              onClick={() => {
                setObserved(meta.features);
                setNoise(0.2);
                setRate(0.3);
              }}
            >
              Missing + noisy
            </button>
          </div>
          <div className="control">
            Available measurements
            <div className="feature-switches">
              {meta.features.map((f) => (
                <button
                  className={observed.includes(f) ? "on" : ""}
                  key={f}
                  onClick={() => {
                    setObserved(
                      observed.includes(f)
                        ? observed.filter((x) => x !== f)
                        : [...observed, f],
                    );
                    predict(null);
                  }}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>
          <Slider
            label="Chance a reading is missing"
            value={rate}
            onChange={(v) => {
              setRate(v);
              predict(null);
            }}
          />
          <Slider
            label="Measurement noise (relative)"
            value={noise}
            onChange={(v) => {
              setNoise(v);
              predict(null);
            }}
            max={0.5}
          />
          <small className="control-help">
            Start at zero for clean readings. Higher values simulate missing or
            less precise measurements.
          </small>
          <Select
            label="Target coverage (%)"
            value={target}
            onChange={(v) => {
              setTarget(+v);
              predict(null);
            }}
            options={[80, 90, 95, 99]}
          />
          <details className="advanced-settings">
            <summary>Advanced experiment options</summary>
            <Select
              label="Missingness mechanism"
              value={mechanism}
              onChange={(v) => {
                setMechanism(v);
                predict(null);
              }}
              options={["MCAR", "MAR", "MNAR"]}
            />
            <Select
              label="Synthetic climate perturbation"
              value={shift}
              onChange={(v) => {
                setShift(v);
                predict(null);
              }}
              options={[
                { value: "", label: "None" },
                { value: "temperature_plus_2C", label: "Temperature +2°C" },
                { value: "temperature_plus_4C", label: "Temperature +4°C" },
                { value: "humidity_minus_10pp", label: "Humidity −10 points" },
                { value: "rainfall_minus_20pct", label: "Rainfall −20%" },
              ]}
            />
            <Select
              label="Uncertainty method"
              value={method}
              onChange={(v) => {
                setMethod(v);
                predict(null);
              }}
              options={["global", "mondrian"]}
            />
            <small>
              MCAR = random missingness. MAR uses observed covariates; MNAR can
              depend on hidden readings. Global uses one threshold; Mondrian
              groups observation counts.
            </small>
          </details>
          <button
            className="button wide"
            disabled={busy}
            onClick={explorerView === "compare" ? compare : inference}
          >
            {busy
              ? "Computing…"
              : explorerView === "compare"
                ? "Compare trained models"
                : "Find candidate crops"}
            <Icon name="arrow" />
          </button>
        </Panel>
        <div>
          <Panel title="How likely is each crop?" tag={short(model)}>
            {prediction ? (
              <>
                <Probability data={prediction.probabilities} />
                <div className="result-footer">
                  <span>
                    Point prediction <b>{prediction.prediction}</b>
                  </span>
                  <span>
                    Observed <b>{prediction.mask.filter(Boolean).length}/7</b>
                  </span>
                  <span>
                    Set size <b>{prediction.set_size}</b>
                  </span>
                </div>
              </>
            ) : (
              <div className="blank-state">
                <Icon name="lab" />
                <h3>Ready when you are.</h3>
                <p>
                  Pick an example on the left and click “Find candidate crops”.
                  You can start with all measurements, then try removing a few.
                </p>
              </div>
            )}
          </Panel>
          <Panel title="Your candidate crops" tag="1 − P(CROP) ≤ q">
            {prediction ? (
              <>
                <SetView labels={prediction.set} />
                <p className="muted">
                  Threshold q = {String(prediction.threshold)} ·{" "}
                  {prediction.abstain
                    ? "Abstain: set is not a singleton."
                    : "Provisional singleton; correctness is not guaranteed."}
                </p>
                <Table
                  rows={Object.entries(prediction.probabilities)
                    .map(([crop, p], i) => ({
                      crop,
                      p,
                      score: prediction.score[i],
                      included: prediction.set.includes(crop),
                    }))
                    .sort((a, b) => b.p - a.p)}
                  columns={[
                    { key: "crop", label: "Crop" },
                    { key: "p", label: "Probability", format: pct },
                    { key: "score", label: "Score", format: (x) => num(x, 4) },
                    {
                      key: "included",
                      label: "Included",
                      format: (x) => (x ? "● Yes" : "—"),
                    },
                  ]}
                />
                <details>
                  <summary>Threshold support and provenance</summary>
                  <pre>
                    {JSON.stringify(
                      {
                        thresholds: prediction.thresholds,
                        provenance: prediction.provenance,
                      },
                      null,
                      2,
                    )}
                  </pre>
                </details>
              </>
            ) : (
              <p className="muted">
                Empty, singleton, multi-label and full-label sets are preserved.
              </p>
            )}
          </Panel>
          {labRows.length > 0 && (
            <Panel
              title="Same inputs. Different likelihoods."
              tag="SHARED CORRUPTION"
            >
              <Table
                rows={labRows}
                columns={[
                  { key: "model", label: "Model", format: short },
                  { key: "prediction", label: "Crop" },
                  { key: "confidence", label: "Top probability", format: pct },
                  { key: "size", label: "Set size" },
                  {
                    key: "correct",
                    label: "Correct*",
                    format: (x) => (x ? "Yes" : "No"),
                  },
                ]}
              />
              <small>
                *Label used only after inference for this development
                illustration.
              </small>
            </Panel>
          )}
          <div className="disclosure">
            These use saved clean-development thresholds. User-controlled masks,
            noise or shifts can mismatch calibration. Live sets do not inherit
            the final evaluation's coverage.
          </div>
        </div>
      </div>
    </>
  );
}
