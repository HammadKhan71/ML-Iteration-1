# TERRA Research Observatory

React + Three.js frontend, a loopback FastAPI inference server, and a one-file Windows launcher. All five main sections use the actual fitted Gaussian classifiers or frozen measured results. The procedural field is an illustration, not a satellite/field measurement.

## Run without commands

Double-click `dist/TERRA.exe`. It extracts its embedded runtime, starts a server on a free loopback port and opens your default browser. Python, Node and an internet connection are not required by the packaged app. First extraction/model import can take several seconds. Use **Close dashboard** in the top-right app menu to stop the server; closing a browser tab alone does not stop it. Windows code signing has not been performed.

## Run from source

From the repository root:

```powershell
python -m pip install -r phase2/dashboard/requirements.txt
python -m phase2.manuscript.build
python -m phase2.dashboard.prepare
python phase2/dashboard/launcher.py
```

The existing fitted model, provisional thresholds and frozen final results must be present. Missing artifact errors identify the absent file; restore the original Phase 2 results rather than refitting or recalibrating from final-test outcomes. `prepare` checks the final freeze and exports **only fitting and development raw records** for the executable. Raw final calibration/test records are not packaged.

## Build frontend

From `phase2/dashboard/frontend/` with Node/npm and Bun installed:

```powershell
npm ci --offline --ignore-scripts --no-audit --no-fund
bun run build
```

React 19.2.8, React DOM 19.2.8, scheduler 0.27.0 and Three.js 0.180.0 are vendored as official npm tarballs. `package-lock.json` records SHA-512 integrity and the tarballs retain their MIT license files. The session could not reach the registry; the packages were recovered from the user's existing npm cache and validated by npm's recorded integrity. No runtime CDN, font or external asset request is needed. Bun 1.4.2 built the delivered frontend; Node 24.14.0 was available.

## Build Windows executable

After frontend/manuscript generation, from the repository root:

```powershell
python -m phase2.dashboard.package --full
```

The single `.exe` includes static frontend files, Python numerical dependencies, the original fitted model, frozen tables/figures, provisional thresholds, permitted development/fitting exports, research replays and manuscript PDF. A manifest checks embedded artifact hashes. Build tools are not needed on the destination PC. Keep the source tree for rebuilding and the original final freeze for full research provenance.

`TERRA.exe --self-test` checks bundled model inference, a zero-budget episode, embedded integrity and an original research replay, then writes `TERRA-self-test.json` beside the executable. `--smoke --no-browser` checks local-server startup and exits. In restricted execution environments localhost sockets may be blocked even when model/self-tests pass; distinguish that environmental restriction from a completed browser launch check.

## Navigation

| Section | Data and behavior |
| --- | --- |
| Home | Live preview with all readings or weather only, and final benchmark highlights |
| Project Walkthrough | Nine-stage guide, equations, crop classes, metrics, reproducibility details and an optional Three.js field illustration |
| Crop Explorer | Unified classification and uncertainty view, quick presets, optional model comparison and expandable technical controls |
| Measurement Lab | A0-A8, three cost schedules, declared budgets, physical noise, 100-outcome utilities and step playback |
| Results | Frozen Tables A-C, configuration filtering, JSON export, measured frontier and manuscript |

Technical audit is available inside Results and the app menu. The top bar holds the main navigation, animation toggle, and app menu.

Live sets are always **provisional**. The Crop Explorer intentionally uses saved clean-development thresholds; user-controlled corruption can mismatch that calibration. Acquisition uses the weather-plus-soil development calibration mixture, with a visible caveat for all-missing masks. The live confidence cutoff is 0.8, singleton stopping is off, empty-set loss is 23, and the default target is 90%. Frozen final terminal thresholds are never used to change live acquisition choices.

Recorded Prompt 07 traces can be played step-by-step and regenerated using the exact original development row, seed, noise, cost configuration and stopping choices. The replay verifier removes runtime-only fields before comparing canonical traces. A9 remains isolated in the research evaluator and is not exposed as an ordinary live policy.

## Verification

```powershell
python -m pytest phase2/tests -q --junitxml=phase2/dashboard/artifacts/test_results.xml
git diff --exit-code -- configs src outputs report requirements.txt run_experiment.py
```

All prior 131 research tests and 15 new presentation integration tests passed (146 total). New tests cover development-only IDs, actual posterior normalization, all targets, all-missing behavior, deterministic/budgeted acquisition, bundle/zero budget, original trace regeneration, artifact integrity, API request/schema guards, allowlisted result files and the reduced-motion frontend. HTTP endpoint functions and guards are checked in process; the restricted shell environment cannot open localhost sockets, so the executable was additionally launched through native Windows. All five main sections, the Three.js field, live inference/acquisition, deterministic replay, embedded integrity and shutdown were verified in Edge.

No frozen numerical source, model parameter, threshold, analysis plan or final result is modified by the presentation layer. Historical Phase 1 test inspection, fixed stratification, repeated corruptions, synthetic costs and conditional bootstrap uncertainty remain required context. Satellite integration is future work.

Start on Home and switch the live preview to **Weather only** to see how missing soil readings affect a real model output. **Explore these readings** carries the selected readings into Crop Explorer. Use the presets there to compare clean, weather-only, or missing and noisy inputs. In Measurement Lab, set a spending limit and play the resulting decisions.

Home’s background is an aerial field photograph by [Hakan Yalcin on Unsplash](https://unsplash.com/photos/0eaMn1aLfNs). The image is bundled for offline use.

## Code organization and packaging

The frontend entry loads App, which composes navigation and page components. DashboardContext and hooks/useDashboardController.js own shared state and API actions. pages/ contains Home, Crop Explorer, Measurement Lab, Results and Audit. components/ contains reusable controls and trace playback; lib/ contains API and formatting helpers; data/walkthrough.js contains the project story. Styles are separated into base, theme and walkthrough files.

After changing the frontend, rebuild it before packaging. For presentation-only updates that retain the same Python dependencies:

```powershell
python -m phase2.dashboard.package --source phase2/dashboard/dist/TERRA.exe --output phase2/dashboard/dist/TERRA-new.exe
```

The refresh verifies updated archive entries and backend modules while preserving compressed dependencies. Run the new executable with --self-test before replacing an existing release. Use --full after changing Python dependencies or the launcher. Both modes verify the original research freeze and regenerate the permitted presentation bundle. The build/ directory is disposable; vendored packages, fitted models, threshold artifacts, measured results and manuscript are required and retained.

Refactor verification is recorded in artifacts/refactor_verification.json. React server rendering checks cover every page, navigation and the walkthrough; they do not replace an interactive browser or WebGL test. The earlier browser verification remains historical evidence for the navigation design.

## Code organization and packaging

App composes navigation and page components. DashboardContext and hooks/useDashboardController.js own shared state and API actions. pages/ contains Home, Crop Explorer, Measurement Lab, Results and Audit. components/ contains reusable controls and trace playback; lib/ contains API and formatting helpers; data/walkthrough.js contains the project story. Styles are separated into base, theme and walkthrough files.

Rebuild the frontend before packaging. For presentation updates that keep the same Python dependencies:

```powershell
python -m phase2.dashboard.package --source phase2/dashboard/dist/TERRA.exe --output phase2/dashboard/dist/TERRA-new.exe
```

The refresh verifies updated archive entries and backend modules while preserving compressed dependencies. Run the new executable with --self-test before replacing a release. Use --full after changing dependencies or the launcher. Both modes verify the original research freeze and prepare the permitted presentation bundle. build/ is disposable; vendored packages, models, threshold artifacts, measured results and manuscript are retained.

See artifacts/refactor_verification.json for cleanup and verification. React server rendering checks cover every page, navigation and the walkthrough; effects and WebGL are excluded. Earlier browser verification remains historical evidence for the navigation design.

The repository [main README](../../README.md) contains the current project overview and results. Phase instruction prompts and redundant acceptance/readme summaries were removed after completion; scientific protocols, implementation history, manuscript source and measured findings are retained.
