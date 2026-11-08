import { useState } from "react";
import DecisionBadge from "../components/DecisionBadge";
import { askQuestion } from "../services/api";

export default function AskPage({ lastResult, onResult }) {
  const [question, setQuestion] = useState("");
  const [adaptive, setAdaptive] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    if (!question.trim()) return;
    setBusy(true);
    setError("");
    try {
      const res = await askQuestion(question.trim(), { topK: 3, adaptive });
      onResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <h2>Ask Questions</h2>
      <div className="card">
        <form onSubmit={handleSubmit}>
          <textarea
            rows={3}
            placeholder="Ask a question about your uploaded PDFs..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <div className="row" style={{ marginTop: 12, justifyContent: "space-between" }}>
            <label className="row" style={{ fontSize: 13, color: "var(--muted)" }}>
              <input
                type="checkbox"
                checked={adaptive}
                onChange={(e) => setAdaptive(e.target.checked)}
              />
              Use Adaptive TrustRAG (NLI + Confidence + Abstention)
            </label>
            <button className="btn" type="submit" disabled={busy || !question.trim()}>
              {busy ? "Evaluating..." : "Ask TrustRAG"}
            </button>
          </div>
        </form>
        {error && <p style={{ color: "var(--red)", marginBottom: 0 }}>{error}</p>}
      </div>

      {lastResult && (
        <div className="card">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
            <DecisionBadge decision={lastResult.decision} />
            <div style={{ fontSize: 13, color: "var(--muted)" }}>
              {lastResult.confidence !== undefined && (
                <>
                  Confidence: <strong>{(lastResult.confidence * 100).toFixed(1)}%</strong> • Attempts:{" "}
                  <strong>{lastResult.retrieval_attempts}</strong> •{" "}
                </>
              )}
              Model: <strong>{lastResult.model_name}</strong>
            </div>
          </div>

          {lastResult.reason && (
            <p style={{ fontSize: 13, color: "var(--muted)", marginTop: 0 }}>{lastResult.reason}</p>
          )}

          <p style={{ whiteSpace: "pre-wrap", fontSize: 15 }}>{lastResult.answer}</p>

          <h4>Sources ({lastResult.sources?.length || 0})</h4>
          {(lastResult.sources || []).map((s) => (
            <div
              key={s.chunk_id}
              style={{
                borderTop: "1px solid var(--border)",
                paddingTop: 10,
                marginTop: 10,
                fontSize: 13
              }}
            >
              <strong>[{s.source_id}]</strong> {s.document_name} (p.{s.page_number}, score:{" "}
              {s.score})
              <div style={{ color: "var(--muted)", marginTop: 4 }}>{s.excerpt}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
