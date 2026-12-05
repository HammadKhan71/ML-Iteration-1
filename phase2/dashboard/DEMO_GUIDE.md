# TERRA guided demo

Double-click `dist/TERRA.exe`. The top glass navigation contains **Home**, **Walkthrough**, **Crop Explorer**, **Measurement Lab** and **Results**. The three-dot app menu contains technical audit and shutdown; the round motion control toggles animations.

## A simple path through the project

1. **Home:** introduce the three connected questions: which crop is plausible, how uncertain is the recommendation, and what should we measure next? The animated field is illustrative.

2. **Walkthrough:** step through all nine research stages. Use the numbered stage cards to jump, Previous/Next to progress, and “Try this part of the project” to open the relevant interactive view. Each stage shows input, process and output. The reference shelf has every crop label, Gaussian conditioning equations, baselines, all 16 static subsets, Monte Carlo checks, metrics, data isolation and reproducibility paths.

3. **Crop Explorer:** choose an example and keep the “All measurements” preset for an easy first run. Click “Find candidate crops”. Then try “Weather only” or “Missing + noisy”. Candidate probabilities and the uncertainty set appear together. A small set is not a per-farm guarantee; empty and multiple-crop sets mean abstention. “Compare models” is an optional mode; model/seed and detailed corruption controls are expandable.

4. **Measurement Lab:** choose an example, a policy, a cost schedule and a budget. Click “Find the next measurement”, then play the timeline. Explain that the budget is a maximum; the policy may buy nothing. Saved noisy_A8 research replay can be regenerated and verified exactly. The simulator cannot show hidden readings to ordinary policies before purchase.

5. **Results:** read the measured tables, final accuracy-cost plot, filtered configurations and manuscript. M8/global has 28.03% smaller mean sets than M4/global in matched conditions, with slightly lower coverage. In the primary noisy full-budget comparison, A8 has90.00% accuracy at cost0.354, entropy96.14% at cost1.086 and no acquisition85.08% at cost0. Do not claim universal superiority.

6. **Technical audit:** open it inside Results or the app menu. Check original frozen inputs, embedded hashes, class/feature order and limitations. Historical Phase1 test inspection, fixed stratification, repeated synthetic corruption and conditional bootstrap intervals remain disclosed.

## Key explanations

- Missing features are marginalized; M8 also includes assumed measurement noise.

- Conformal scores are1 minus class probability, with a corrected order-statistic threshold and inclusive ties.

- Live sets are provisional. Final terminal thresholds do not change acquisition decisions.

- Empty-set guarded loss is23 for22 classes. Empty predictions are never a successful uncertainty reduction.

- Conditional Gaussian mixture samples estimate possible future measurements; they are not access to hidden truth.

- Costs are synthetic units. Satellite integration, real-farm reliability and rupee savings are not established.

- Numerical inference stays on CPU. Three.js is a lightweight browser illustration, with reduced-motion and WebGL fallback.

## Close

Open the three-dot menu and choose **Close dashboard**. Closing the browser tab alone does not stop the server.
