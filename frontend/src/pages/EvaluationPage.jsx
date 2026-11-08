import { useEffect, useState } from "react";
import { getEvaluationResults, rerunEvaluation } from "../services/api";

export default function EvaluationPage() {
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [cacheBust, setCacheBust] = useState(Date.now());

  async function load() {
    try {
      setData(await getEvaluationResults());
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    load();
  }, []);

  async function handleRerun() {
    setBusy(true);
    setError("");
    try {
      setData(await rerunEvaluation());
      setCacheBust(Date.now());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
        <h2 style={{ margin: 0 }}>Evaluation & Reliability</h2>
        <button className="btn btn-secondary" onClick={handleRerun} disabled={busy}>
          {busy ? "Running..." : "Re-run M9 Benchmark"}
        </button>
      </div>
      {error && <p style={{ color: "var(--red)" }}>{error}</p>}

      {data && (
        <>
          <div className="card">
            <h3>Baseline Comparison (n_test = {data.n_test})</h3>
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Accuracy</th>
                  <th>Abst. Prec</th>
                  <th>Abst. Rec</th>
                  <th>Abst. F1</th>
                  <th>AURC</th>
                  <th>ECE</th>
                  <th>Brier</th>
                </tr>
              </thead>
              <tbody>
                {data.baselines.map((b) => (
                  <tr key={b.name}>
                    <td><strong>{b.name}</strong></td>
                    <td>{b.accuracy.toFixed(4)}</td>
                    <td>{b.abstention_precision.toFixed(4)}</td>
                    <td>{b.abstention_recall.toFixed(4)}</td>
                    <td>{b.abstention_f1.toFixed(4)}</td>
                    <td>{b.aurc.toFixed(4)}</td>
                    <td>{b.ece.toFixed(4)}</td>
                    <td>{b.brier.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="card">
            <h3>Ablation Study</h3>
            <table>
              <thead>
                <tr>
                  <th>Configuration</th>
                  <th>Accuracy</th>
                  <th>Abst. F1</th>
                  <th>AURC</th>
                  <th>ECE</th>
                  <th>Brier</th>
                </tr>
              </thead>
              <tbody>
                {data.ablations.map((a) => (
                  <tr key={a.name}>
                    <td><strong>{a.name}</strong></td>
                    <td>{a.accuracy.toFixed(4)}</td>
                    <td>{a.abstention_f1.toFixed(4)}</td>
                    <td>{a.aurc.toFixed(4)}</td>
                    <td>{a.ece.toFixed(4)}</td>
                    <td>{a.brier.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid-2">
            <div className="card">
              <h4>Risk-Coverage Curve</h4>
              <img
                className="plot-img"
                src={`/api/evaluation/plots/risk_coverage_comparison.png?t=${cacheBust}`}
                alt="Risk-Coverage Comparison"
              />
            </div>
            <div className="card">
              <h4>Baseline Comparison</h4>
              <img
                className="plot-img"
                src={`/api/evaluation/plots/baseline_comparison.png?t=${cacheBust}`}
                alt="Baseline Comparison"
              />
            </div>
            <div className="card">
              <h4>Ablation Study</h4>
              <img
                className="plot-img"
                src={`/api/evaluation/plots/ablation_study.png?t=${cacheBust}`}
                alt="Ablation Study"
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
