import DecisionBadge from "../components/DecisionBadge";

export default function EvidencePage({ lastResult }) {
  if (!lastResult || !lastResult.evidence) {
    return (
      <div>
        <h2>Evidence Analysis</h2>
        <div className="card">
          <p style={{ color: "var(--muted)" }}>
            Ask a question with Adaptive TrustRAG enabled to inspect NLI support, contradiction,
            cross-passage consistency, and extracted confidence signals.
          </p>
        </div>
      </div>
    );
  }

  const { evidence, features, decision, confidence } = lastResult;

  return (
    <div>
      <h2>Evidence Analysis</h2>
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <div>
            <strong>Evidence Status:</strong> {evidence.status.toUpperCase()}
          </div>
          <DecisionBadge decision={decision} />
        </div>
        <div className="grid-2" style={{ marginTop: 16 }}>
          <div>
            <div>Max Entailment (Support): <strong>{(evidence.support_score * 100).toFixed(1)}%</strong></div>
            <div>Max Contradiction: <strong>{(evidence.contradiction_score * 100).toFixed(1)}%</strong></div>
            <div>Mean Neutral: <strong>{(evidence.neutral_score * 100).toFixed(1)}%</strong></div>
          </div>
          <div>
            <div>Consistency Score: <strong>{(evidence.consistency.consistency_score * 100).toFixed(1)}%</strong></div>
            <div>Support Coverage: <strong>{(evidence.coverage_ratio * 100).toFixed(1)}%</strong></div>
            <div>Estimated Confidence: <strong>{(confidence * 100).toFixed(1)}%</strong></div>
          </div>
        </div>
      </div>

      {evidence.consistency.contradiction_pairs?.length > 0 && (
        <div className="card">
          <h3>Detected Conflicts</h3>
          {evidence.consistency.contradiction_pairs.map((p, i) => (
            <div key={i} style={{ borderTop: "1px solid var(--border)", paddingTop: 10, marginTop: 8 }}>
              <strong>
                {p.chunk_a_id} vs {p.chunk_b_id}
              </strong>{" "}
              (contradiction: {p.contradiction_score})
              <div style={{ color: "var(--muted)", fontSize: 13 }}>A: {p.snippet_a}</div>
              <div style={{ color: "var(--muted)", fontSize: 13 }}>B: {p.snippet_b}</div>
            </div>
          ))}
        </div>
      )}

      {features && (
        <div className="card">
          <h3>Confidence Feature Signals (12)</h3>
          <table>
            <thead>
              <tr>
                <th>Signal</th>
                <th>Value</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(features).map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>{Number(v).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
