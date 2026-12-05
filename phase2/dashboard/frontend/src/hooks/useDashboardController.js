import { useEffect, useRef, useState } from "react";
import { api, setToken } from "../lib/api";
export default function useDashboardController() {
  const [meta, setMeta] = useState(null),
    [tables, setTables] = useState(null),
    [error, setError] = useState(""),
    [tab, setTab] = useState("Overview"),
    [motion, setMotion] = useState(() => !matchMedia("(prefers-reduced-motion: reduce)").matches),
    [pending, setPending] = useState(0);
  const busy = pending > 0;
  const previousTab = useRef(tab);
  const [record, setRecord] = useState(0),
    [model, setModel] = useState("M8_noise_aware"),
    [method, setMethod] = useState("global"),
    [target, setTarget] = useState(90),
    [observed, setObserved] = useState([
      "N",
      "P",
      "K",
      "temperature",
      "humidity",
      "ph",
      "rainfall",
    ]),
    [noise, setNoise] = useState(0),
    [rate, setRate] = useState(0),
    [mechanism, setMechanism] = useState("MCAR"),
    [shift, setShift] = useState(""),
    [seed, setSeed] = useState(42),
    [prediction, predict] = useState(null),
    [labRows, setLabRows] = useState([]);
  const [policy, setPolicy] = useState("A8"),
    [cost, setCost] = useState("B"),
    [budget, setBudget] = useState(7),
    [scenario, setScenario] = useState("noisy"),
    [initial, setInitial] = useState("weather"),
    [episode, setEpisode] = useState(null),
    [replays, setReplays] = useState({}),
    [replayKey, setReplayKey] = useState(""),
    [replayResult, setReplayResult] = useState(null),
    [audit, setAudit] = useState(null),
    [resultKind, setResultKind] = useState("acquisition"),
    [measured, setMeasured] = useState([]),
    [resultScenario, setResultScenario] = useState("noisy");
  const [explorerView, setExplorerView] = useState("simple");
  const run = async (f) => {
    setPending((count) => count + 1);
    setError("");
    try {
      await f();
    } catch (e) {
      setError(e.message);
    } finally {
      setPending((count) => count - 1);
    }
  };
  useEffect(() => {
    run(async () => {
      const m = await api("meta");
      setToken(m.token);
      setMeta(m);
      setRecord(m.records[0]);
      setTables(await api("tables"));
      const r = await api("replays");
      setReplays(r);
      setReplayKey(Object.keys(r)[0]);
    });
  }, []);
  useEffect(() => {
    if (tab === "Experiments")
      run(async () => setMeasured(await api("results/" + resultKind)));
    if (tab === "Model Audit" && !audit)
      run(async () => setAudit(await api("audit")));
  }, [tab, resultKind]);
  useEffect(() => {
    predict(null);
    setLabRows([]);
  }, [
    record,
    model,
    method,
    target,
    observed,
    noise,
    rate,
    mechanism,
    shift,
    seed,
  ]);
  useEffect(
    () => setEpisode(null),
    [
      record,
      policy,
      model,
      method,
      target,
      cost,
      budget,
      scenario,
      initial,
      seed,
    ],
  );
  useEffect(() => {
    if (previousTab.current === tab) return;
    previousTab.current = tab;
    document.getElementById("main-content")?.focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [tab]);
  const request = () => ({
    row_id: +record,
    model_id: model,
    observed,
    missing_rate: rate,
    noise,
    shift: shift || null,
    mechanism,
    seed: +seed,
    target: +target,
    method,
  });
  const inference = () =>
    run(async () => predict(await api("infer", request())));
  const compare = () =>
    run(async () => {
      const rows = [];
      for (const m of meta.models) {
        const d = await api("infer", { ...request(), model_id: m });
        rows.push({
          model: m,
          prediction: d.prediction,
          confidence: Math.max(...Object.values(d.probabilities)),
          size: d.set_size,
          correct: d.prediction === d.true_label_evaluation_only,
        });
      }
      setLabRows(rows);
      predict(await api("infer", request()));
    });
  const acquire = () =>
    run(async () =>
      setEpisode(
        await api("episode", {
          row_id: +record,
          policy,
          model_id: model,
          method,
          target: [90, 95].includes(+target) ? +target : 90,
          cost_name: cost,
          budget: +budget,
          scenario,
          mask_name: initial,
          seed: +seed,
        }),
      ),
    );

  return {
    meta,
    setMeta,
    tables,
    setTables,
    error,
    setError,
    tab,
    setTab,
    motion,
    setMotion,
    busy,
    record,
    setRecord,
    model,
    setModel,
    method,
    setMethod,
    target,
    setTarget,
    observed,
    setObserved,
    noise,
    setNoise,
    rate,
    setRate,
    mechanism,
    setMechanism,
    shift,
    setShift,
    seed,
    setSeed,
    prediction,
    predict,
    labRows,
    setLabRows,
    policy,
    setPolicy,
    cost,
    setCost,
    budget,
    setBudget,
    scenario,
    setScenario,
    initial,
    setInitial,
    episode,
    setEpisode,
    replays,
    setReplays,
    replayKey,
    setReplayKey,
    replayResult,
    setReplayResult,
    audit,
    setAudit,
    resultKind,
    setResultKind,
    measured,
    setMeasured,
    resultScenario,
    setResultScenario,
    explorerView,
    setExplorerView,
    run,
    request,
    inference,
    compare,
    acquire,
  };
}
