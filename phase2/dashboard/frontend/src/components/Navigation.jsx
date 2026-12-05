import { useDashboard } from "../DashboardContext";
import { Icon } from "./ui";
import { api } from "../lib/api";
export default function Navigation() {
  const { meta, setError, tab, setTab, motion, setMotion, run } =
    useDashboard();
  return (
    <div className="top-shell">
      <div className="glass-topbar">
        <button
          className="brand brand-home"
          aria-label="TERRA home"
          onClick={() => setTab("Overview")}
        >
          <div className="brand-icon">
            <Icon name="leaf" />
          </div>
          <div>
            TERRA<small>CROP INTELLIGENCE</small>
          </div>
        </button>
        <nav aria-label="Main navigation">
          {meta.tabs.map((t, i) => (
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
                window.scrollTo({ top: 0, behavior: "smooth" });
              }}
            >
              <Icon name={["grid", "play", "leaf", "nodes", "chart"][i]} />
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
            aria-label={motion ? "Turn animations off" : "Turn animations on"}
            title="Toggle animations"
            onClick={() => setMotion(!motion)}
          >
            {motion ? "◉" : "○"}
          </button>
          <details className="app-menu">
            <summary aria-label="App menu">•••</summary>
            <div>
              <span className="status">
                <span className="dot" /> RUNNING ON YOUR PC
              </span>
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
