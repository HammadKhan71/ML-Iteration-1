export const stages = [
  {
    id: "01",
    title: "The starting question",
    label: "Why this project?",
    tone: "The best next step might be a measurement.",
    story:
      "A crop classifier can perform well when every measurement is available. The more useful research question is: what can we recommend when soil tests are missing or noisy, and which test is worth buying next?",
    input: "A crop recommendation benchmark and the Phase 1 Gaussian baseline.",
    process:
      "Extend prediction into a sequence: robust probabilities → plausible crops → useful measurements.",
    output:
      "Three connected research contributions, evaluated separately and together.",
    details: [
      [
        "Base paper",
        "The IoT crop recommendation study by Sawant and colleagues motivates agricultural sensing. This project extends the tabular decision problem; it does not reproduce the physical sensors.",
      ],
      [
        "Contribution 1",
        "Gaussian classification with missing-feature marginalization and explicit measurement-noise likelihoods.",
      ],
      [
        "Contribution 2",
        "Split and observation-count Mondrian conformal prediction sets.",
      ],
      [
        "Contribution 3",
        "Guarded conformal-set loss reduction per unit measurement cost.",
      ],
    ],
    math: "Measure what helps the decision, then report what remains uncertain.",
  },
  {
    id: "02",
    title: "Meet the dataset",
    label: "Seven measurements",
    tone: "2,200 records. 22 crop classes. Seven inputs.",
    story:
      "Each original row has nitrogen, phosphorus, potassium, temperature, humidity, pH, rainfall and a crop label. Stable record IDs and a checksum keep every later experiment connected to its source.",
    input: "The verified Crop Recommendation CSV.",
    process:
      "Check schema, class ordering, duplicate checks and dataset SHA-256; save the split manifest.",
    output:
      "990 fitting · 242 development · 528 final calibration · 440 test records.",
    details: [
      [
        "Fitting · 990",
        "Fit model parameters and preprocessing; never borrow final labels to improve a model.",
      ],
      [
        "Development · 242",
        "Implementation checks, provisional calibration, policy selection and exploratory pilots.",
      ],
      [
        "Final calibration · 528",
        "Calibrate each frozen terminal procedure independently in Prompt 08.",
      ],
      [
        "Test · 440",
        "Evaluate frozen procedures. Historical Phase 1 inspection of this benchmark partition remains a disclosed limitation.",
      ],
    ],
    math: "Features: N, P, K, temperature, humidity, pH, rainfall\nTarget: one of 22 crop classes",
  },
  {
    id: "03",
    title: "Make the inputs imperfect",
    label: "Corruption lab",
    tone: "Stress the information, not just the classifier.",
    story:
      "The research simulates missing values, noisy measurements and selected numerical climate perturbations. Competing models receive identical generated inputs so the comparison is fair.",
    input: "An original record, fitting statistics and a deterministic seed.",
    process:
      "Apply a declared shift, add Gaussian measurement error, then mask unavailable inputs.",
    output:
      "Observed readings, an explicit Boolean mask and assumed noise variances.",
    details: [
      [
        "MCAR",
        "Missing completely at random: measurement availability is simulated independently of feature values.",
      ],
      [
        "MAR",
        "Missing at random given declared observed covariates: weather values influence the missingness mechanism.",
      ],
      [
        "MNAR",
        "Missing not at random: availability can depend on the hidden measurement itself.",
      ],
      [
        "Structured masks and shifts",
        "Weather-only, soil-only, no observations and other fixed masks; temperature, humidity and rainfall perturbations. These are synthetic stress tests, not proof of climate adaptation.",
      ],
    ],
    math: "Reference → synthetic shift → measurement noise → missingness mask",
    go: "Crop Explorer",
  },
  {
    id: "04",
    title: "Predict with what is observed",
    label: "Contribution 1",
    tone: "Missing measurements are integrated out.",
    story:
      "The fitted Gaussian model calculates crop probabilities using only the observed dimensions. M8 also accounts for assumed measurement error, which changes how strongly a noisy reading should influence a recommendation.",
    input:
      "Observed values, observation mask and assumed measurement variance.",
    process:
      "Evaluate class likelihoods, combine them with fitted class priors and normalize the posteriors.",
    output: "One normalized probability per crop in the verified class order.",
    details: [
      [
        "M4 · Diagonal",
        "Assumes diagonal class covariance and marginalizes missing features.",
      ],
      [
        "M7 · Full covariance",
        "Uses regularized full class covariance with shrinkage 0.50.",
      ],
      [
        "M8 · Noise-aware",
        "Uses the same fitted covariance as M7 and adds observation-noise variance to the likelihood.",
      ],
      [
        "Measured finding",
        "Clean macro F1 is 0.9909 for all three. Under declared positive-noise conditions, M8 averages 0.9213 versus 0.8171 for M4. Covariance alone has no consistent advantage.",
      ],
    ],
    math: "p(c | observed) ∝ prior(c) × Gaussian(observed; mean_c, covariance_c + noise)\nNo observed features → fitted class priors",
    go: "Crop Explorer",
  },
  {
    id: "05",
    title: "Turn probabilities into candidate sets",
    label: "Contribution 2",
    tone: "Sometimes the honest answer is more than one crop.",
    story:
      "Conformal prediction uses labeled calibration records to choose a score threshold. Each candidate crop whose score is below or equal to the threshold enters the prediction set. Empty sets are preserved; they are not replaced by the top crop.",
    input: "Model posteriors and separate labeled calibration scores.",
    process:
      "Use the finite-sample corrected order statistic. Global uses one threshold; Mondrian uses observation-count groups.",
    output: "Empty, singleton, multiple-label or full-label prediction sets.",
    details: [
      [
        "Score and rank",
        "Score = 1 − probability. Rank = ceil((n + 1) × (1 − alpha)). With 528 calibration records, the 95% rank is 503. Rank overflow returns the full label set.",
      ],
      [
        "Four targets",
        "80%, 90%, 95% and 99%. The primary acquisition decision target is 90%; final terminal sets are calibrated separately.",
      ],
      [
        "Mondrian groups",
        "G1: 0–2 observed features; G2: 3–4; G3: 5–7. Support below 20 triggers conservative full-label fallback.",
      ],
      [
        "Interpretation",
        "Coverage is a marginal statement under appropriate assumptions, not a guarantee for one farm or an arbitrary shift. Live sets in this app are provisional.",
      ],
    ],
    math: "score(c) = 1 − p(c | x)\nInclude crop c when score(c) ≤ q\nAbstain when the set is empty or contains multiple crops.",
    go: "Crop Explorer",
  },
  {
    id: "06",
    title: "Check reliability before acquiring",
    label: "Independent evaluation",
    tone: "Small sets are useful only alongside coverage.",
    story:
      "The study compares global and Mondrian sets under matched calibration conditions, then deliberately mismatches calibration and evaluation. It records failures, sparse groups, empty sets and probability quality rather than hiding them.",
    input:
      "Frozen Gaussian models, declared corruption protocols and separate calibration/evaluation records.",
    process:
      "Measure coverage, set size, singleton correctness, empty/full rates, per-class/group results and probability metrics.",
    output:
      "A reliability picture that includes negative and inconclusive findings.",
    details: [
      [
        "Final matched result · 95% target",
        "M8 + Global averages 95.73% coverage and 2.477 crops, versus 95.81% and 3.441 crops for M4 + Global.",
      ],
      [
        "Efficiency comparison",
        "M8 global sets are 28.03% smaller on average, with slightly lower average empirical coverage.",
      ],
      [
        "Important negatives",
        "Mondrian does not improve average efficiency; development temperature scaling worsened average probability quality.",
      ],
      [
        "Calibration mismatch",
        "The declared mismatch contrasts reduce average coverage by 22.41 percentage points. Matched synthetic noise is not a field reliability guarantee.",
      ],
    ],
    math: "Coverage = correct crop included / evaluated outcomes\nEfficiency = prediction-set cardinality, reported with coverage",
    go: "Experiments",
  },
  {
    id: "07",
    title: "Choose the next soil measurement",
    label: "Contribution 3",
    tone: "Estimate the value of a test before paying for it.",
    story:
      "An episode starts with temperature, humidity and rainfall. N, P, K and pH remain hidden. The policy samples possible future readings from the fitted conditional Gaussian mixture and evaluates how useful each affordable action might be.",
    input:
      "Public observations, available actions, assumed noise and a remaining budget.",
    process:
      "Sample 100 joint candidate outcomes per action, update hypothetical posteriors and sets, then compare expected utility.",
    output:
      "Purchase one selected action, charge its cost, reveal only those readings and repeat until stopping.",
    details: [
      [
        "Guarded objective",
        "Loss is set cardinality when nonempty, otherwise 23 for 22 crop classes. A8 divides expected loss reduction by action cost. An empty set is never a successful reduction.",
      ],
      [
        "Costs",
        "A: all tests cost 1. B: N=4, P=3, K=3, pH=1. C: discounted NPK bundle=7 plus separate pH. Overlap charges only the declared cost for newly acquired features. Costs are synthetic units.",
      ],
      [
        "Policies",
        "A0 full, A1 none, A2 random, A3 cheapest, A4 fixed order, A5 static subset, A6 entropy, A7 unweighted conformal, A8 cost-aware conformal. A9 is an isolated privileged oracle in research results.",
      ],
      [
        "Stopping and isolation",
        "Confidence ≥0.8 requires a nonempty set; budget, affordability, no positive utility or all soil readings can also stop. Ordinary policies never receive hidden reference values or the true crop. A singleton loss can stop acquisition below confidence.",
      ],
    ],
    math: "A8 utility = (current guarded loss − expected future loss) / action cost\nFuture outcomes are model-based samples, not access to hidden truth.",
    go: "Acquisition Simulator",
  },
  {
    id: "08",
    title: "Freeze, calibrate and test",
    label: "Final benchmark evidence",
    tone: "Final thresholds cannot rewrite earlier decisions.",
    story:
      "Before reserved access, the project freezes source and model hashes, splits, scenarios, seeds, policies, budgets, stopping and analysis. Each terminal acquisition procedure receives independent final calibration. Test outcomes do not change acquisition choices.",
    input:
      "The frozen configuration and independent Phase 2 calibration/test roles.",
    process:
      "Run 10 classification/reliability seeds and 3 acquisition seeds; retain row IDs, outcomes, thresholds and traces.",
    output:
      "5,940 classification rows, 7,920 reliability rows and 520 aggregated acquisition configurations.",
    details: [
      [
        "Actual workload",
        "180,576 calibration episodes and 150,480 test acquisition episodes reuse 528 and 440 original rows; they are not independent new agricultural samples.",
      ],
      [
        "Statistics",
        "1,000 paired original-record bootstrap draws keep all seeds of a record together. Intervals are conditional on fitted thresholds and do not resample calibration variability.",
      ],
      [
        "Audit trail",
        "67 frozen inputs, a freeze SHA-256, access log, row-level outcomes, paired comparisons and 15 measured figures.",
      ],
      [
        "What did not happen",
        "No final thresholds were fed back into the policy. No final-test-driven policy selection or satellite integration was performed.",
      ],
    ],
    math: "Freeze → calibration terminal outputs → final thresholds\nSame frozen policy → test terminal outputs → reported metrics",
    go: "Experiments",
  },
  {
    id: "09",
    title: "Read the results honestly",
    label: "What we learned",
    tone: "Lower cost is a trade-off, not automatic superiority.",
    story:
      "In the primary noisy schedule-B comparison with budget 11, A8 improves over no acquisition, but entropy buys more information and achieves higher point accuracy. Candidate-set coverage and point-prediction accuracy answer different questions.",
    input:
      "Frozen measured tables, paired differences, ablations and failure cases.",
    process:
      "Compare accuracy, coverage, candidate-set size and actual cost jointly.",
    output:
      "All three contributions implemented; mixed research evidence with an auditable handoff.",
    details: [
      [
        "No acquisition → A8",
        "Accuracy rises from 85.08% to 90.00%; A8 mean cost is 0.354 synthetic units and final coverage is 96.06%.",
      ],
      [
        "A8 versus entropy",
        "Entropy reaches 96.14% accuracy at mean cost 1.086. A8 is cheaper but loses 6.14 percentage points in accuracy in this comparison.",
      ],
      [
        "Limits",
        "One stratified benchmark, historical Phase 1 test inspection, synthetic costs/corruptions and Gaussian assumptions. No per-farm, arbitrary-shift, yield or rupee-saving claim.",
      ],
      [
        "Where to inspect everything",
        "Results contains measured Tables A–C, filters, exports and the manuscript. Open its technical audit for model metadata and integrity. The Measurement Lab provides deterministic research replay.",
      ],
    ],
    math: "A useful claim reports performance + uncertainty + cost + conditions.",
    go: "Experiments",
  },
];
