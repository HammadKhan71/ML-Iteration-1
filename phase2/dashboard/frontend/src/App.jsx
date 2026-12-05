import { DashboardContext } from "./DashboardContext";
import useDashboardController from "./hooks/useDashboardController";
import Navigation from "./components/Navigation";
import { Icon } from "./components/ui";
import Walkthrough from "./Walkthrough";
import OverviewPage from "./pages/OverviewPage";
import ExplorerPage from "./pages/ExplorerPage";
import AcquisitionPage from "./pages/AcquisitionPage";
import ResultsPage from "./pages/ResultsPage";
import AuditPage from "./pages/AuditPage";
export default function App() {
  const controller = useDashboardController();
  const { meta, tables, error, tab, setTab, motion, busy } = controller;
  if (!meta || !tables)
    return (
      <div className="loading">
        <div className="brand-icon">
          <Icon name="leaf" />
        </div>
        <h1>TERRA</h1>
        <p>{error || "Connecting to your research workspace…"}</p>
        {error && (
          <button className="button" onClick={() => location.reload()}>
            Retry connection
          </button>
        )}
      </div>
    );
  return (
    <DashboardContext.Provider value={controller}>
      <div className={"app glass-app " + (!motion ? "paused" : "")}>
        <div className="ambient-orb orb-one" />
        <div className="ambient-orb orb-two" />
        <Navigation />
        <main>
          <header className="context-header">
            <div className="breadcrumb">
              TERRA <span>/</span>{" "}
              {
                {
                  Overview: "HOME",
                  "Crop Explorer": "CROP EXPLORER",
                  "Acquisition Simulator": "MEASUREMENT LAB",
                  Experiments: "RESULTS",
                  "Project Walkthrough": "PROJECT WALKTHROUGH",
                  "Model Audit": "TECHNICAL AUDIT",
                }[tab]
              }
            </div>
            <span className="local-indicator">
              <span className="dot" /> LOCAL · PRIVATE · CPU
            </span>
          </header>
          <div className="content" key={tab}>
            {error && (
              <div className="error" role="alert">
                {error}
              </div>
            )}
            {tab === "Project Walkthrough" && (
              <Walkthrough go={setTab} classes={meta.classes} />
            )}
            {tab === "Overview" && <OverviewPage />}
            {tab === "Crop Explorer" && <ExplorerPage />}
            {tab === "Acquisition Simulator" && <AcquisitionPage />}
            {tab === "Experiments" && <ResultsPage />}
            {tab === "Model Audit" && <AuditPage />}
            <footer>
              <span>TERRA / ML RESEARCH</span>
              <span>
                ROBUST CLASSIFICATION → CONFORMAL SETS → ADAPTIVE ACQUISITION
              </span>
              <span>LOCAL CPU</span>
            </footer>
          </div>
        </main>
        {busy && (
          <div className="working">
            <span /> COMPUTING FROM RESEARCH ARTIFACTS
          </div>
        )}
      </div>
    </DashboardContext.Provider>
  );
}
