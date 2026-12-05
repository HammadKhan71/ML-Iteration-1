import { useDashboard } from "../DashboardContext";
import { Select } from "./ui";
import { short } from "../lib/format";
export default function ModelControls() {
  const {
    meta,
    record,
    setRecord,
    model,
    setModel,
    seed,
    setSeed,
    predict,
    setLabRows,
    setEpisode,
  } = useDashboard();
  return (
    <>
      <Select
        label="Choose an example"
        value={record}
        onChange={(v) => {
          setRecord(+v);
          predict(null);
          setLabRows([]);
          setEpisode(null);
        }}
        options={(meta?.records || []).map((id, i) => ({
          value: id,
          label: `Example ${i + 1} · record ${id}`,
        }))}
      />
      <details className="advanced-settings">
        <summary>Classifier and random seed</summary>
        <Select
          label="Gaussian classifier"
          value={model}
          onChange={(v) => {
            setModel(v);
            predict(null);
            setLabRows([]);
            setEpisode(null);
          }}
          options={(meta?.models || []).map((x) => ({
            value: x,
            label: short(x),
          }))}
        />
        <label className="control">
          Repeatable random seed
          <input
            type="number"
            min="0"
            max="2147483647"
            value={seed}
            onChange={(e) => setSeed(+e.target.value)}
          />
        </label>
        <small>
          Same settings and seed reproduce the same simulated measurements.
          Examples come from development records.
        </small>
      </details>
    </>
  );
}
