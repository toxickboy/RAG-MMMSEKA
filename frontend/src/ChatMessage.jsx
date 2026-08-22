import './ChatMessage.css';

export function ChatMessage({ message, isUser }) {
  return (
    <div className={`msg-row ${isUser ? 'user' : 'assistant'}`}>
      <div className="msg-bubble">
        {isUser ? (
          <p className="msg-text">{message}</p>
        ) : (
          <>
            <p className="msg-text">{message.answer}</p>
            {message.sources && message.sources.length > 0 && (
              <details className="sources">
                <summary>Sources ({message.sources.length})</summary>
                <ul>
                  {message.sources.map((src, i) => (
                    <li key={i}>
                      <strong>{src.source_path || `doc ${src.document_id}`}</strong>
                      {src.page && <span> p.{src.page}</span>}
                      <blockquote>{src.quote}</blockquote>
                    </li>
                  ))}
                </ul>
              </details>
            )}
            {message.unsupported_claims && message.unsupported_claims.length > 0 && (
              <div className="unsupported">
                <strong>⚠ Unsupported claims:</strong>
                <ul>
                  {message.unsupported_claims.map((c, i) => (
                    <li key={i}>{c}</li>
                  ))}
                </ul>
              </div>
            )}
            <div className="meta">
              <span>mode: {message.mode}</span>
              <span>route: {message.route}</span>
            </div>
          </>
        )}
      </div>
    </div>
  );
}