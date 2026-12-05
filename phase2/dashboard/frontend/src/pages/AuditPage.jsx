import { useDashboard } from "../DashboardContext";
import { api } from "../lib/api";
import { Metric, Panel } from "../components/ui";
export default function AuditPage() {
  const { setTab, busy, audit, setAudit, run } = useDashboard();
  return (
    <>
      <div className="page-title">
        <div>
          <button className="text-button" onClick={() => setTab("Experiments")}>
            ← Back to results
          </button>
          <br />
          <span className="eyebrow">PROVENANCE / REPRODUCIBILITY</span>
          <h1>Every result has a trail.</h1>
          <p>
            Inspect trained model metadata, freeze integrity and the limits of
            the research claims.
          </p>
        </div>
        <button
          className="button secondary"
          disabled={busy}
          onClick={() => run(async () => setAudit(await api("audit")))}
        >
          Verify integrity again ↗
        </button>
      </div>
      {audit ? (
        <>
          <div className="metrics">
            <Metric
              label="FROZEN INPUTS"
              value={audit.verified_artifacts}
              detail={audit.mode}
            />
            <Metric
              label="FINAL-STAGE TESTS"
              value="131 / 131"
              detail="Previous complete research suite"
            />
            <Metric
              label="CALIBRATION EPISODES"
              value="180,576"
              detail="Repeated evaluations of 528 rows"
            />
            <Metric
              label="LIVE DATA ACCESS"
              value="DEV ONLY"
              detail="242 permitted development rows"
            />
          </div>
          <div className="two-col">
            <Panel title="Model specification" tag="ACTUAL FITTED MODELS">
              <p>
                M4 diagonal; M7 regularized full covariance; M8 same covariance
                with explicit observation noise.
              </p>
              <dl>
                <dt>Shrinkage</dt>
                <dd>{audit.model.shrinkage}</dd>
                <dt>Feature order</dt>
                <dd>{audit.model.features.join(" → ")}</dd>
                <dt>Class order</dt>
                <dd>{audit.model.classes.join(", ")}</dd>
                <dt>Freeze SHA-256</dt>
                <dd className="hash">{audit.freeze}</dd>
              </dl>
            </Panel>
            <Panel title="Research boundaries" tag="REQUIRED CONTEXT">
              {audit.limitations.map((x) => (
                <div className="finding warning" key={x}>
                  <b>{x}</b>
                </div>
              ))}
              <p>
                Satellite integration and real-world climate adaptation remain
                future work. This dashboard does not train models, tune final
                policies, or recalibrate final thresholds.
              </p>
            </Panel>
          </div>
          <Panel title="Final verification manifest" tag="SAVED AUDIT">
            <pre>{JSON.stringify(audit.verification, null, 2)}</pre>
          </Panel>
        </>
      ) : (
        <p>Checking saved hashes…</p>
      )}
    </>
  );
}
