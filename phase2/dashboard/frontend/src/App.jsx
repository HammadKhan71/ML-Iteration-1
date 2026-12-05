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
        <Navigation />
        <main id="main-content" tabIndex={-1}>
          <div className={tab === "Overview" ? "content home-content" : "content"} data-page={tab} key={tab}>
            {error && (
              <div className="error" role="alert">
                {error}
              </div>
            )}
            {tab === "Project Walkthrough" && (
              <Walkthrough go={setTab} classes={meta.classes} motion={motion} />
            )}
            {tab === "Overview" && <OverviewPage />}
            {tab === "Crop Explorer" && <ExplorerPage />}
            {tab === "Acquisition Simulator" && <AcquisitionPage />}
            {tab === "Experiments" && <ResultsPage />}
            {tab === "Model Audit" && <AuditPage />}
            <footer>
              <span>TERRA · Crop recommendation research</span>
              <span>Group 75</span>
            </footer>
          </div>
        </main>
        {busy && (
          <div className="working" role="status">
            <span /> Working…
          </div>
        )}
      </div>
    </DashboardContext.Provider>
  );
}
