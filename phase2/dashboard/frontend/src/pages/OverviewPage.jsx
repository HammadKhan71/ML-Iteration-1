import { useDashboard } from "../DashboardContext";
import { Icon, Metric, Panel } from "../components/ui";
import { pct } from "../lib/format";
import Field from "../Field";
export default function OverviewPage() {
  const { meta, tables, setTab, motion } = useDashboard();
  return (
    <>
      <div className="intro-line">
        <span className="eyebrow">
          PRECISION AGRICULTURE / RESEARCH EDITION
        </span>
        <span className="muted">FROZEN EVALUATION · DEC 2026</span>
      </div>
      <div className="hero">
        <div className="hero-copy">
          <span className="pill">FROM UNCERTAINTY TO INFORMED ACTION</span>
          <h1>
            Measure less.
            <br />
            Understand <em>more.</em>
          </h1>
          <p>
            A crop recommendation framework that accounts for missing
            information, expresses uncertainty, and decides what to measure
            next.
          </p>
          <button
            className="button"
            onClick={() => setTab("Acquisition Simulator")}
          >
            Try the measurement lab <Icon name="arrow" />
          </button>
          <div className="hero-foot">
            <span>22 CROP CLASSES</span>
            <i />
            <span>07 FEATURES</span>
            <i />
            <span>03 CONTRIBUTIONS</span>
          </div>
        </div>
        <Field motion={motion} />
      </div>
      <section className="start-here">
        <div>
          <span className="eyebrow">FIRST TIME HERE?</span>
          <h3>Start with the story. Then try it yourself.</h3>
          <p>
            The guided walkthrough explains the whole project in nine short
            stages.
          </p>
        </div>
        <button
          className="button secondary"
          onClick={() => setTab("Project Walkthrough")}
        >
          Take the project tour <Icon name="arrow" />
        </button>
        <button className="text-button" onClick={() => setTab("Crop Explorer")}>
          Or explore a crop example ↗
        </button>
      </section>
      <div className="metrics">
        <Metric
          label="FINAL COVERAGE · M8 GLOBAL"
          value={pct(
            tables.B.find(
              (x) => x.model === "M8_noise_aware" && x.method === "global",
            ).final_coverage,
          )}
          detail="95% target · matched-condition average"
        />
        <Metric
          label="MEAN CANDIDATE CROPS"
          value="2.477"
          detail="M8 global · 28.03% smaller than M4"
        />
        <Metric
          label="FROZEN TEST RECORDS"
          value={meta.completion.unique_test_records}
          detail="528 independent Phase 2 calibration rows"
        />
        <Metric
          label="RESEARCH CONTRIBUTIONS"
          value="03 / 03"
          detail="Implemented and benchmark evaluated"
        />
      </div>
      <div className="two-col">
        <Panel title="One decision. Three layers." tag="FRAMEWORK">
          <div className="layers">
            {[
              [
                "01",
                "Robust probabilities",
                "Marginalize missing features. Model measurement noise.",
              ],
              [
                "02",
                "Plausible crop sets",
                "Communicate uncertainty using conformal prediction.",
              ],
              [
                "03",
                "Adaptive measurement",
                "Estimate the value of the next soil test per unit cost.",
              ],
            ].map(([n, t, b]) => (
              <div key={n}>
                <span>{n}</span>
                <section>
                  <h4>{t}</h4>
                  <p>{b}</p>
                </section>
                <Icon name="arrow" />
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="What the evidence actually says" tag="FINAL RESULTS">
          <div className="finding">
            <b>Noise modeling has the clearest benefit.</b>
            <p>
              M8 noisy-input macro F1 is 0.9213. Full covariance alone gives no
              consistent advantage.
            </p>
          </div>
          <div className="finding warning">
            <b>Low cost comes with a trade-off.</b>
            <p>
              A8 achieves 90.00% accuracy at cost 0.354; entropy achieves 96.14%
              at cost 1.086 in the primary noisy comparison.
            </p>
          </div>
          <button className="text-button" onClick={() => setTab("Experiments")}>
            Inspect all comparisons ↗
          </button>
        </Panel>
      </div>
      <div className="disclosure">
        Research benchmark, not a field deployment. Fixed stratification,
        historical Phase 1 test inspection and simulated costs limit
        generalization.
      </div>
    </>
  );
}
