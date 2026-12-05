import { useDashboard } from "../DashboardContext";
import { Icon, Metric, Panel, Select, Trace } from "../components/ui";
import { num, policyNames } from "../lib/format";
import ModelControls from "../components/ModelControls";
import Field from "../Field";
export default function AcquisitionPage() {
  const {
    meta,
    motion,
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
          <span className="eyebrow">
            CONTRIBUTION 03 / SEQUENTIAL DECISIONS
          </span>
          <h1>Which soil test is worth it?</h1>
          <p>
            Weather first. Buy soil measurements only after the policy selects
            an affordable action.
          </p>
        </div>
        <span className="pill">SYNTHETIC COST UNITS</span>
      </div>
      <div className="task-guide">
        <span>
          <b>1</b> Pick an example
        </span>
        <span>
          <b>2</b> Set your test budget
        </span>
        <span>
          <b>3</b> Run and play the decisions
        </span>
      </div>
      <div className="workbench">
        <Panel title="Plan a measurement session" className="controls">
          <ModelControls />
          <Select
            label="Acquisition policy"
            value={policy}
            onChange={setPolicy}
            options={policyNames.map((x, i) => ({
              value: "A" + i,
              label: "A" + i + " · " + x,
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
            label="Budget"
            value={budget}
            onChange={(v) => setBudget(+v)}
            options={meta.cost_schedules[cost].budgets}
          />
          <Select
            label="Measurement quality"
            value={scenario}
            onChange={setScenario}
            options={["clean", "noisy"]}
          />
          <details className="advanced-settings">
            <summary>Advanced session options</summary>
            <Select
              label="Initial observation mask"
              value={initial}
              onChange={setInitial}
              options={["weather", "weather_ph", "none", "full"]}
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
          </details>
          <small className="control-help">
            Your budget is a maximum. The policy can stop early and spend less.
            Costs here are simulated relative units.
          </small>
          <button className="button wide" disabled={busy} onClick={acquire}>
            {busy
              ? "Evaluating candidate outcomes…"
              : "Find the next measurement"}
            <Icon name="play" />
          </button>
          <small>
            100 joint Monte Carlo outcomes/action. Empty-set penalty 23.
            Confidence stop 0.8. Seeds reproduce physical readings and
            decisions.
          </small>
        </Panel>
        <div>
          <Panel title="Acquisition timeline" tag="PROVISIONAL LIVE">
            {episode ? (
              <>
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
                    label="TERMINAL SET"
                    value={episode.trace.terminal_set.length}
                    detail="candidate crops"
                  />
                </div>
                <Trace trace={episode.trace} classes={meta.classes} />
                <div className="result-footer">
                  {episode.trace.stop_reason.replaceAll("_", " ")} ·
                  evaluation-only correctness:{" "}
                  {episode.evaluation_only.correct ? "correct" : "incorrect"}
                </div>
              </>
            ) : (
              <div className="blank-state">
                <Field motion={motion} />
                <p>
                  Choose an example and a budget, then click “Find the next
                  measurement”. Play the timeline to see what was purchased and
                  why.
                </p>
              </div>
            )}
          </Panel>
          <div className="disclosure">
            Live settings are exploratory. Weather-plus-soil masks match the
            provisional mixture; all-missing masks are a sensitivity outside it.
            Final terminal thresholds are never fed back into policies.
            Singleton loss can stop further acquisition even below confidence.
          </div>
        </div>
      </div>
      <Panel title="Replay the recorded research" tag="PROMPT 07 · DEVELOPMENT">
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
      </Panel>
    </>
  );
}
