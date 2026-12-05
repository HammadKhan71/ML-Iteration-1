import { useDashboard } from "../DashboardContext";
import { Panel, Select, Table } from "../components/ui";
import { pct, num, short, policyNames } from "../lib/format";
export default function ResultsPage() {
  const {
    tables,
    setTab,
    resultKind,
    setResultKind,
    measured,
    resultScenario,
    setResultScenario,
  } = useDashboard();
  const proposed = tables.C.find((row) => row.policy === "A8");
  const entropy = tables.C.find((row) => row.policy === "A6");
  return (
    <>
      <div className="page-title">
        <div>
          <h1>Benchmark results</h1>
          <p>
            Final results from 440 original test rows, calibrated separately on
            528 records.
          </p>
        </div>
        <div className="results-actions">
          <button className="text-button" onClick={() => setTab("Model Audit")}>
            Technical audit ↗
          </button>
          <a
            className="button secondary"
            href="/api/manuscript"
            target="_blank"
            rel="noreferrer"
          >
            Read manuscript ↗
          </a>
        </div>
      </div>
      <Panel title="How much did each policy spend?" tag="Noisy readings · budget 11">
        <p>The cost-aware policy spent fewer units per example than the entropy policy, with lower top-crop accuracy.</p>
        <div className="result-comparison">
          {[[proposed, "Cost-aware (A8)"], [entropy, "Entropy (A6)"]].map(([row, label]) => (
            <div className="result-comparison-row" key={row.policy}>
              <strong>{label}</strong>
              <div className="probabilities" aria-hidden="true">
                <div className="prob-row cost-bar"><div><i style={{ width: (row.mean_cost / Math.max(proposed.mean_cost, entropy.mean_cost)) * 100 + "%" }} /></div></div>
              </div>
              <span>{num(row.mean_cost)} cost units</span>
              <span>{pct(row.accuracy)} accuracy</span>
            </div>
          ))}
        </div>
      </Panel>
      <div className="two-col">
        <Panel title="Crop prediction with missing or noisy readings" tag="Macro F1">
          <Table
            rows={tables.A}
            columns={[
              { key: "model", label: "Model", format: short },
              { key: "clean_f1", label: "Clean", format: num },
              { key: "missing_input_f1", label: "Missing", format: num },
              { key: "noisy_input_f1", label: "Noise", format: num },
            ]}
          />
          <p className="muted">
            10 seeds; missing = 28 positive/structured conditions, noise = 5
            positive levels. EGNB includes a fitting-only median adapter, so its
            row duplicates M2.
          </p>
        </Panel>
        <Panel title="How often the crop set includes the answer" tag="95% target">
          <Table
            rows={tables.B}
            columns={[
              { key: "model", label: "Model", format: short },
              { key: "method", label: "Method" },
              { key: "final_coverage", label: "Coverage", format: pct },
              { key: "mean_set_size", label: "Size", format: num },
              { key: "empty_rate", label: "Empty", format: pct },
            ]}
          />
          <p className="muted">
            Equal-weight mean over 24 matched conditions × 10 seeds. M8 sets are
            smaller, with slightly lower average coverage.
          </p>
        </Panel>
      </div>
      <Panel
        title="C · Adaptive measurement acquisition"
        tag="NOISY · BUDGET 11"
      >
        <Table
          rows={tables.C}
          columns={[
            {
              key: "policy",
              label: "Policy",
              format: (x) => x + " · " + policyNames[+x.slice(1)],
            },
            { key: "accuracy", label: "Accuracy", format: pct },
            { key: "coverage", label: "Final coverage", format: pct },
            { key: "mean_set_size", label: "Mean set size", format: num },
            { key: "mean_cost", label: "Mean cost", format: num },
            { key: "empty_rate", label: "Empty rate", format: pct },
          ]}
        />
        <p className="muted">
          Relative schedule B; M8/global provisional90% objective, independent
          global95% terminal calibration; 3 corruption seeds. Mean size below
          one includes empty sets.
        </p>
      </Panel>
      <div className="two-col">
        <Panel title="Accuracy–cost frontier" tag="MEASURED">
          <img
            className="figure"
            src="/api/figure/09_accuracy_cost.png"
            alt="Measured policy accuracy against synthetic acquisition cost"
          />
        </Panel>
        <Panel title="Hypotheses: mixed evidence" tag="H1–H3">
          <div className="finding">
            <b>H1 · Missing/noisy classification</b>
            <p>
              Noise-aware likelihood helps under noise. Covariance alone has no
              consistent benefit.
            </p>
          </div>
          <div className="finding">
            <b>H2 · Calibrated prediction sets</b>
            <p>
              Matched results are broadly consistent with nominal coverage.
              Mismatch substantially degrades coverage; Mondrian does not
              improve average efficiency.
            </p>
          </div>
          <div className="finding warning">
            <b>H3 · Cost-aware acquisition</b>
            <p>
              A8 improves accuracy over no acquisition, but is less accurate
              than entropy at a lower cost. No universal superiority claim.
            </p>
          </div>
        </Panel>
      </div>
      <Panel title="Explore measured configurations" tag="READ ONLY">
        <div className="inline-controls">
          <Select
            label="Result family"
            value={resultKind}
            onChange={(v) => {
              setResultKind(v);
              setResultScenario("all");
            }}
            options={["acquisition", "reliability", "ablation", "frontiers"]}
          />
          <Select
            label="Scenario filter"
            value={resultScenario}
            onChange={setResultScenario}
            options={[
              "all",
              ...new Set(measured.map((x) => x.scenario).filter(Boolean)),
            ]}
          />
          <button
            className="button secondary"
            onClick={() => {
              const blob = new Blob([JSON.stringify(measured, null, 2)], {
                type: "application/json",
              });
              const url = URL.createObjectURL(blob);
              const a = document.createElement("a");
              a.href = url;
              a.download = "terra-" + resultKind + ".json";
              a.click();
              URL.revokeObjectURL(url);
            }}
          >
            Export measured JSON ↓
          </button>
        </div>
        <Table
          rows={measured
            .filter(
              (x) =>
                resultScenario === "all" ||
                !x.scenario ||
                x.scenario === resultScenario,
            )
            .slice(0, 200)}
          columns={Object.keys(measured[0] || {})
            .slice(0, 16)
            .map((k) => ({
              key: k,
              label: k.replaceAll("_", " "),
              format: (v) => (typeof v === "number" ? num(v, 4) : String(v)),
            }))}
        />
        <small>
          Shows first 200 filtered rows; export includes the complete selected
          result family.
        </small>
      </Panel>
      <div className="disclosure">
        Repeated seeds are not independent farms. Paired intervals cluster by
        original record and are conditional on fitted thresholds. The legacy
        macro_f1_cluster_p column tests correctness, not direct macro F1
        significance.
      </div>
    </>
  );
}
