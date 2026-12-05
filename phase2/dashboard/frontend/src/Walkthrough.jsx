import { useRef, useState } from "react";

import { stages } from "./data/walkthrough";
import Field from "./Field";
import WalkthroughVisual from "./components/WalkthroughVisual";

export default function Walkthrough({ go, classes = [], motion = true }) {
  const [index, setIndex] = useState(0);
  const [showField, setShowField] = useState(false);
  const heading = useRef(null);
  const s = stages[index];
  const choose = (i) => {
    if (i === index) return;
    setIndex(i);
    requestAnimationFrame(() => {
      heading.current?.focus({ preventScroll: true });
      document.querySelector(".story-card")?.scrollIntoView({
        behavior: motion && !matchMedia("(prefers-reduced-motion: reduce)").matches ? "smooth" : "instant",
        block: "start",
      });
    });
  };
  return (
    <div className="walkthrough">
      <div className="page-title">
        <div>
          <h1>How Terra works</h1>
          <p>Explore how readings become crop recommendations. Follow each stage and try the ideas along the way.</p>
        </div>
        <div className="walk-progress">
          <strong>
            {s.id}
            <small> / 09</small>
          </strong>
          <span>Stages</span>
          <div className="walk-progress-track" aria-hidden="true">
            <i style={{ "--stage-progress": (index + 1) / stages.length }} />
          </div>
        </div>
      </div>
      <nav className="journey-strip" aria-label="Project stages">
        {stages.map((x, i) => (
          <button
            aria-current={index === i ? "step" : undefined}
            key={x.id}
            className={
              i === index
                ? "journey-stop current"
                : i < index
                  ? "journey-stop visited"
                  : "journey-stop"
            }
            onClick={() => choose(i)}
          >
            <span className="journey-node">{x.id}</span>
            <b>{x.label}</b>
          </button>
        ))}
      </nav>
      <article className="story-card" key={s.id}>
        <div className="story-hero">
          <div className="story-copy">
            <span className="story-stage">Stage {s.id} / {stages.length}</span>
            <h2 ref={heading} tabIndex={-1}>{s.title}</h2>
            <h3>{s.tone}</h3>
            <p className="story-lead">{s.story}</p>
            {s.go && <button className="text-button" onClick={() => go(s.go)}>
              {{ "Crop Explorer": "Try in Crop Explorer", "Acquisition Simulator": "Try in Measurement Lab", Experiments: "Inspect the results" }[s.go]} ↗
            </button>}
          </div>
          <WalkthroughVisual stage={s.id} />
        </div>
        <div className="story-flow">
          {[
            ["Input", s.input],
            ["What happens", s.process],
            ["Output", s.output],
          ].map(([label, copy], i) => (
            <div key={label}>
              <span>
                <i>{i + 1}</i>
                {label}
              </span>
              <p>{copy}</p>
            </div>
          ))}
        </div>
        <details className="stage-research">
          <summary>Research details for this stage</summary>
          <div className="story-details">
          {s.details.map(([title, copy]) => (
            <section key={title}>
              <div>
                <h4>{title}</h4>
                <p>{copy}</p>
              </div>
            </section>
          ))}
          </div>
        </details>
        <details className="story-formula">
          <summary>Show the method</summary>
          <pre>{s.math}</pre>
        </details>
        <div className="story-actions">
          <button
            className="button secondary"
            disabled={index === 0}
            onClick={() => choose(index - 1)}
          >
            ← Previous stage
          </button>
          <span className="stage-position">{index + 1} of {stages.length} stages</span>
          <button
            className="button"
            onClick={() => (index < 8 ? choose(index + 1) : go("Experiments"))}
          >
            {index < 8 ? "Next stage →" : "Explore the evidence →"}
          </button>
        </div>
      </article>
      <section className="reference-shelf">
        <div className="panel-head">
          <div>
            <h3>Research reference</h3>
          </div>
        </div>
        <details onToggle={(event) => setShowField(event.currentTarget.open)}>
          <summary>3D field illustration</summary>
          {showField && <Field motion={motion} />}
        </details>
        <details>
          <summary>All seven inputs and all 22 crop classes</summary>
          <p>
            Nitrogen (N), phosphorus (P), potassium (K), temperature, humidity,
            pH and rainfall. The crop label is the evaluation target, never an
            ordinary acquisition-policy input.
          </p>
          <div className="set-view">
            {classes.map((c) => (
              <span className="crop" key={c}>
                {c}
              </span>
            ))}
          </div>
        </details>
        <details>
          <summary>
            Conditional Gaussian sampling: the exact calculation
          </summary>
          <p>
            For observed dimensions S and candidate dimensions J, condition each
            crop Gaussian on the noisy readings. Draw a crop according to the
            current posterior, then jointly sample candidate readings for that
            crop. Bundled features retain their covariance.
          </p>
          <pre>{`A = Sigma_SS + D_observed
mean_J_given_S = mu_J + Sigma_JS solve(A, x_S - mu_S)
cov_J_given_S = Sigma_JJ - Sigma_JS solve(A, Sigma_SJ)
sampled observed covariance = cov_J_given_S + D_future`}</pre>
          <p>
            Cholesky solves, symmetric covariance correction and controlled
            jitter support numerical stability. Completely missing inputs use
            the prior-weighted mixture. These model-based draws may be wrong
            under Gaussian misspecification or informative missingness.
          </p>
        </details>
        <details>
          <summary>Baselines, static subsets and Monte Carlo checks</summary>
          <p>
            The wider classifier study includes Gaussian Naive Bayes, the
            adapted Phase 2 EGNB pipeline, median/KNN imputation, random forest
            and histogram gradient boosting, alongside M4/M7/M8. EGNB and the
            median pipeline are identical saved procedures; their duplicate
            result is disclosed.
          </p>
          <p>
            All 16 subsets of N, P, K and pH were evaluated for the static
            baseline on permitted development data. Candidate sample counts 32,
            64, 100, 128 and 256 were checked on a limited pilot before
            retaining 100. The diagonal baseline uses diagonal conditional
            sampling. Entropy and conformal policies share model, sampler,
            measurement realizations, budget and stopping conventions.
          </p>
        </details>
        <details>
          <summary>What each metric means</summary>
          <div className="glossary-grid">
            {[
              ["Accuracy", "How often the top crop is correct."],
              [
                "Macro F1",
                "The average F1 score across crop classes, weighting each class equally.",
              ],
              [
                "Coverage",
                "How often the returned set contains the correct crop.",
              ],
              [
                "Mean set size",
                "How many crops remain in the prediction set on average, including empty sets.",
              ],
              [
                "Singleton accuracy",
                "Correctness among outputs that contain exactly one crop.",
              ],
              [
                "Empty/full-set rate",
                "Frequency of no candidate or all 22 candidates.",
              ],
              [
                "Abstention",
                "The application declines a single recommendation when set size differs from one.",
              ],
              [
                "Brier / NLL / ECE",
                "Different checks of probability quality, confidence and correctness.",
              ],
              [
                "Cost and runtime",
                "Synthetic measurement spending and CPU computation time, reported separately.",
              ],
              [
                "Paired uncertainty",
                "Original-record resampling keeps repeated corruption seeds together.",
              ],
            ].map(([term, meaning]) => (
              <div key={term}>
                <b>{term}</b>
                <p>{meaning}</p>
              </div>
            ))}
          </div>
          <p>
            Intervals do not resample calibration variability. The legacy
            macro_f1_cluster_p output is a paired correctness test, not a direct
            macro-F1 significance test. Use the genuine F1 bootstrap intervals
            for F1 claims.
          </p>
        </details>
        <details>
          <summary>
            Information isolation, reproducibility and saved artifacts
          </summary>
          <p>
            The simulator stores latent references separately from observed
            values. A purchase charges its declared cost before revealing a
            reading. Ordinary policies cannot see hidden truth or crop labels.
            The oracle is isolated and nondeployable. Final thresholds cannot
            alter acquisition decisions.
          </p>
          <pre>{`phase2/results/gaussian/     fitted classifiers and metadata
phase2/results/robustness/   corruption comparisons
phase2/results/conformal/    provisional threshold checks
phase2/results/reliability/  development reliability study
phase2/results/acquisition/  policies, subsets and research traces
phase2/results/final/        frozen results, thresholds and access log
phase2/manuscript/           full paper and measured tables
phase2/dashboard/artifacts/  presentation checks and claim ledger`}</pre>
          <p>
            The final research suite passed 131 tests; the presentation suite
            brings the total to 146. All 67 original frozen inputs remain
            verified. Computation stays on CPU; assigning a Colab GPU alone does
            not accelerate the existing numerical backend.
          </p>
          <pre>python -m pytest phase2/tests -q</pre>
        </details>
      </section>
    </div>
  );
}
