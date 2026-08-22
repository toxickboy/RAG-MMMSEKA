import { useState } from 'react';
import { ingestDocuments } from './api';
import './DocumentUpload.css';

export function DocumentUpload({ onSuccess, disabled }) {
  const [files, setFiles] = useState([]);
  const [status, setStatus] = useState('');

  const handleFiles = (e) => {
    const f = Array.from(e.target.files);
    setFiles(f);
    setStatus('');
  };

  const handleUpload = async () => {
    if (!files.length) return;
    setStatus('Uploading...');
    try {
      const res = await ingestDocuments(files);
      setStatus(`✓ Ingested: ${res.documents} docs, ${res.chunks} chunks`);
      setFiles([]);
      onSuccess?.(res);
    } catch (err) {
      setStatus(`✗ ${err.message}`);
    }
  };

  return (
    <div className="doc-upload">
      <input
        type="file"
        multiple
        accept=".pdf,.html,.htm,.md,.markdown,.txt,.jsonl"
        onChange={handleFiles}
        disabled={disabled}
      />
      {files.length > 0 && (
        <div className="file-list">
          {files.map((f, i) => (
            <span key={i} className="file-chip">
              {f.name} ({(f.size / 1024).toFixed(1)} KB)
            </span>
          ))}
        </div>
      )}
      <button onClick={handleUpload} disabled={disabled || !files.length}>
        Ingest Documents
      </button>
      {status && <div className="status">{status}</div>}
    </div>
  );
}
