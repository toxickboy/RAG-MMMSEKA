import { useState, useEffect, useRef } from 'react';
import { queryRag, healthCheck } from './api';
import { ChatMessage } from './ChatMessage';
import { ChatInput } from './ChatInput';
import { DocumentUpload } from './DocumentUpload';
import './ChatPanel.css';

export function ChatPanel() {
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);
  const [serverUrl, setServerUrl] = useState('http://localhost:8000');
  const messagesEndRef = useRef(null);

  useEffect(() => {
    checkHealth();
  }, []);

  const checkHealth = async () => {
    try {
      const h = await healthCheck();
      setHealth(h);
    } catch {
      setHealth({ status: 'unreachable', store_count: 0 });
    }
  };

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSend = async (question) => {
    const userMsg = question;
    setMessages((m) => [...m, { role: 'user', content: userMsg }]);
    setLoading(true);
    try {
      const res = await queryRag(question, { top_k: 5, rerank: false });
      setMessages((m) => [...m, { role: 'assistant', content: res }]);
    } catch (err) {
      setMessages((m) => [
        ...m,
        { role: 'assistant', content: { answer: `Error: ${err.message}`, mode: 'error' } },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleIngestSuccess = () => {
    checkHealth();
  };

  return (
    <div className="chat-panel">
      <header className="panel-header">
        <h1>RAG-MMMSEKA</h1>
        <div className="health-badge">
          {health ? (
            <>
              <span className={health.status === 'ok' ? 'healthy' : 'unhealthy'}>
                {health.status === 'ok' ? '●' : '○'} {health.status}
              </span>
              {health.store_count !== undefined && (
                <span>{health.store_count} chunks</span>
              )}
            </>
          ) : (
            <span className="checking">checking...</span>
          )}
        </div>
      </header>

      <div className="sidebar">
        <DocumentUpload onSuccess={handleIngestSuccess} disabled={loading} />
      </div>

      <div className="chat-area">
        <div className="messages">
          {messages.map((msg, i) => (
            <ChatMessage
              key={i}
              message={msg.content}
              isUser={msg.role === 'user'}
            />
          ))}
          {loading && <div className="typing">Thinking…</div>}
          <div ref={messagesEndRef} />
        </div>
        <ChatInput onSend={handleSend} disabled={loading} />
      </div>
    </div>
  );
}
