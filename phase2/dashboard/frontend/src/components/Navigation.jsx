import { useDashboard } from "../DashboardContext";
import { Icon } from "./ui";
import { api } from "../lib/api";
export default function Navigation() {
  const { meta, setError, tab, setTab, motion, setMotion, run } =
    useDashboard();
  return (
    <div className="top-shell">
      <a className="skip-link" href="#main-content">Skip to content</a>
      <div className="glass-topbar">
        <button
          className="brand brand-home"
          aria-label="TERRA home"
          onClick={() => setTab("Overview")}
        >
          <div className="brand-icon">
            <Icon name="leaf" />
          </div>
          <span>Terra</span>
        </button>
        <nav aria-label="Main navigation">
          {["Overview", "Crop Explorer", "Acquisition Simulator", "Experiments", "Project Walkthrough"].filter((t) => meta.tabs.includes(t)).map((t) => (
            <button
              key={t}
              aria-current={
                tab === t || (t === "Experiments" && tab === "Model Audit")
                  ? "page"
                  : undefined
              }
              className={
                tab === t || (t === "Experiments" && tab === "Model Audit")
                  ? "nav active"
                  : "nav"
              }
              onClick={() => {
                setTab(t);
                setError("");
              }}
            >
              <span>
                {
                  {
                    Overview: "Home",
                    "Project Walkthrough": "Walkthrough",
                    "Crop Explorer": "Crop Explorer",
                    "Acquisition Simulator": "Measurement Lab",
                    Experiments: "Results",
                  }[t]
                }
              </span>
            </button>
          ))}
        </nav>
        <div className="top-actions">
          <button
            className="motion-toggle"
            aria-label="Animations"
            aria-pressed={motion}
            title="Toggle animations"
            onClick={() => setMotion(!motion)}
          >
            {motion ? "◉" : "○"}
          </button>
          <details className="app-menu" onClick={(event) => {
            if (event.target.closest("button")) event.currentTarget.open = false;
          }}>
            <summary aria-label="App menu">•••</summary>
            <div>
              <button onClick={() => setTab("Project Walkthrough")}>
                How to use TERRA
              </button>
              <button onClick={() => setTab("Model Audit")}>
                Technical audit
              </button>
              <button
                onClick={() =>
                  run(async () => {
                    await api("shutdown", {});
                    setError(
                      "TERRA has closed. You can close this browser tab.",
                    );
                  })
                }
              >
                Close dashboard ↗
              </button>
            </div>
          </details>
        </div>
      </div>
    </div>
  );
}
