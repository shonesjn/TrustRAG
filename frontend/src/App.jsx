import { useState } from "react";
import AskPage from "./pages/AskPage";
import DocumentsPage from "./pages/DocumentsPage";
import EvaluationPage from "./pages/EvaluationPage";
import EvidencePage from "./pages/EvidencePage";

const TABS = [
  { id: "documents", label: "1. Documents" },
  { id: "ask", label: "2. Ask Questions" },
  { id: "evidence", label: "3. Evidence Analysis" },
  { id: "evaluation", label: "4. Evaluation" }
];

export default function App() {
  const [tab, setTab] = useState("documents");
  const [lastResult, setLastResult] = useState(null);

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">TrustRAG</div>
        <div className="subtitle">Confidence-Aware Adaptive RAG</div>
        {TABS.map((t) => (
          <button
            key={t.id}
            className={`nav-btn ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </aside>
      <main className="main">
        {tab === "documents" && <DocumentsPage />}
        {tab === "ask" && <AskPage lastResult={lastResult} onResult={setLastResult} />}
        {tab === "evidence" && <EvidencePage lastResult={lastResult} />}
        {tab === "evaluation" && <EvaluationPage />}
      </main>
    </div>
  );
}
