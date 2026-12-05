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
  return (
    <>
      <div className="page-title">
        <div>
          <span className="eyebrow">FROZEN FINAL EVIDENCE</span>
          <h1>Claims meet the evidence.</h1>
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
      <div className="two-col">
        <Panel title="A · Robust classification" tag="MACRO F1">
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
        <Panel title="B · Conformal reliability" tag="95% TARGET">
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
