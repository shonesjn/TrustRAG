const API_BASE = "";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export function getHealth() {
  return request("/health");
}

export function listDocuments() {
  return request("/api/documents");
}

export function uploadPdf(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/documents/upload", { method: "POST", body: form });
}

export function askQuestion(question, { topK = 3, adaptive = true } = {}) {
  return request("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, top_k: topK, adaptive })
  });
}

export function getEvaluationResults() {
  return request("/api/evaluation/results");
}

export function rerunEvaluation() {
  return request("/api/evaluation/run", { method: "POST" });
}
