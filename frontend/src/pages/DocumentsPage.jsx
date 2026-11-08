import { useEffect, useState } from "react";
import { listDocuments, uploadPdf } from "../services/api";

export default function DocumentsPage() {
  const [docs, setDocs] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [file, setFile] = useState(null);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);

  async function refresh() {
    try {
      const data = await listDocuments();
      setDocs(data.documents || []);
      setTotalChunks(data.total_chunks || 0);
    } catch (err) {
      setStatus(err.message);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setStatus("Uploading & indexing PDF...");
    try {
      const res = await uploadPdf(file);
      setStatus(`Indexed ${res.document_name} (${res.chunks_added} chunks).`);
      setFile(null);
      await refresh();
    } catch (err) {
      setStatus(`Error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <h2>Documents</h2>
      <div className="card">
        <h3>Upload PDF</h3>
        <form onSubmit={handleUpload} className="row">
          <input
            type="file"
            accept=".pdf,application/pdf"
            onChange={(e) => setFile(e.target.files?.[0] || null)}
          />
          <button className="btn" type="submit" disabled={!file || busy}>
            {busy ? "Indexing..." : "Upload & Index"}
          </button>
        </form>
        {status && <p style={{ color: "var(--muted)", marginBottom: 0 }}>{status}</p>}
      </div>

      <div className="card">
        <h3>Indexed Corpus ({totalChunks} total chunks)</h3>
        {docs.length === 0 ? (
          <p style={{ color: "var(--muted)" }}>No documents indexed yet.</p>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Document</th>
                <th>Chunks</th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.document_name}>
                  <td>{d.document_name}</td>
                  <td>{d.chunk_count}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
