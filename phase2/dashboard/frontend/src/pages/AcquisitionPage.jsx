  import { useDashboard } from "../DashboardContext";
  import { Icon, Metric, Panel, Select, SetView, Trace } from "../components/ui";
  import { num, policyNames } from "../lib/format";
  import ModelControls from "../components/ModelControls";
  import { api } from "../lib/api";
  export default function AcquisitionPage() {
    const {
      meta,
      busy,
      method,
      setMethod,
      target,
      setTarget,
      policy,
      setPolicy,
      cost,
      setCost,
      budget,
      setBudget,
      scenario,
      setScenario,
      initial,
      setInitial,
      episode,
      replays,
      replayKey,
      setReplayKey,
      replayResult,
      setReplayResult,
      run,
      acquire,
    } = useDashboard();
    return (
      <>
        <div className="page-title">
          <div>
            <h1>Measurement Lab</h1>
            <p>
              Start with weather readings. Give the model a budget and see whether buying a soil test narrows down the crop options.
            </p>
          </div>
        </div>
        <div className="workbench">
          <Panel title="Plan a measurement session" className="controls">
            <fieldset className="bench-inputs" disabled={busy} aria-label="Measurement session settings">
              <ModelControls />
              <Select
                label="Spending limit"
                value={budget}
                onChange={(v) => setBudget(+v)}
                options={meta.cost_schedules[cost].budgets}
              />
              <small className="control-help">Costs are simulated. The model can stop early and spend less.</small>
              <button className="button wide" disabled={busy} onClick={acquire}>
                {busy ? "Running…" : "Run measurement session"}
                <Icon name="play" />
              </button>
              <details className="advanced-settings">
                <summary>Policy, costs and calibration</summary>
              <Select
                label="Acquisition policy"
                value={policy}
                onChange={setPolicy}
                options={policyNames.map((x, i) => ({
                  value: "A" + i,
                  label: "A" + i + " · " + (i === 8 ? "Cost-aware crop set" : x),
                }))}
              />
              <Select
                label="Cost schedule"
                value={cost}
                onChange={(v) => {
                  setCost(v);
                  setBudget(meta.cost_schedules[v].budgets.at(-1));
                }}
                options={[
                  { value: "A", label: "A · Equal costs" },
                  { value: "B", label: "B · Relative costs" },
                  { value: "C", label: "C · NPK bundle" },
                ]}
              />
              <Select
                label="Measurement quality"
                value={scenario}
                onChange={setScenario}
                options={["clean", "noisy"]}
              />
              <Select
                label="Readings available at the start"
                value={initial}
                onChange={setInitial}
                options={[
                  { value: "weather", label: "Weather only" },
                  { value: "weather_ph", label: "Weather + pH" },
                  { value: "none", label: "No readings" },
                  { value: "full", label: "All readings" },
                ]}
              />
              <Select
                label="Provisional method"
                value={method}
                onChange={setMethod}
                options={["global", "mondrian"]}
              />
              <Select
                label="Provisional coverage (%)"
                value={[90, 95].includes(+target) ? target : 90}
                onChange={(v) => setTarget(+v)}
                options={[90, 95]}
              />
              <small>100 simulated outcomes per action. Empty set penalty 23. Confidence cutoff 0.8.</small>
            </details>
          </fieldset>
        </Panel>
        <div className="bench-results" aria-busy={busy}>
          <Panel title="What the model measured" tag="Live example">
            {episode ? (
              <div className="result-reveal">
                <div className="metrics compact">
                  <Metric
                    label="TOTAL COST"
                    value={num(episode.trace.cost)}
                    detail="relative units"
                  />
                  <Metric
                    label="PURCHASED"
                    value={episode.trace.purchased_measurements}
                    detail="soil features"
                  />
                  <Metric
                    label="CANDIDATES LEFT"
                    value={episode.trace.terminal_set.length}
                    detail="candidate crops"
                  />
                </div>
                <SetView labels={episode.trace.terminal_set} />
                <Trace trace={episode.trace} classes={meta.classes} />
                <div className="result-footer">
                  Top crop was {episode.evaluation_only.correct ? "correct" : "incorrect"} for this saved example.
                </div>
              </div>
            ) : (
              <div className="blank-state" role="status">
                <Icon name="lab" />
                <h3>{busy ? "Evaluating soil tests…" : "Run your first session"}</h3>
                <p>
                  The default setup compares soil tests based on how much they could narrow the crop set per unit of cost.
                </p>
              </div>
            )}
          </Panel>
          <details className="disclosure">
            <summary>How live calibration and stopping work</summary>
            <p>Live sets use thresholds calibrated on a development mixture of weather and soil masks. Starting with no readings falls outside that mixture. A single candidate can leave no worthwhile purchase even below the confidence cutoff. The frozen final results use a separate calibration.</p>
          </details>
        </div>
      </div>
      <details className="research-replay">
        <summary>Replay a saved research session</summary>
        <div className="inline-controls">
          <Select
            label="Saved trace"
            value={replayKey}
            onChange={(v) => {
              setReplayKey(v);
              setReplayResult(null);
            }}
            options={Object.keys(replays)}
          />
          <button
            className="button secondary"
            disabled={busy}
            onClick={() =>
              run(async () =>
                setReplayResult(await api("replay/" + replayKey, {})),
              )
            }
          >
            Regenerate & verify
          </button>
          {replayResult && (
            <span className={replayResult.matches ? "verified" : "empty"}>
              {replayResult.matches
                ? "● Exact deterministic match"
                : "Trace mismatch"}
            </span>
          )}
        </div>
        {replays[replayKey] && (
          <Trace trace={replays[replayKey]} classes={meta.classes} />
        )}
      </details>
    </>
  );
}
