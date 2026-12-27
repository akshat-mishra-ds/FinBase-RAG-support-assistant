function Source({ source }) {
  return (
    <details className="source">
      <summary>
        <strong>{source.category}</strong>: {source.section}
        <span> {source.document}, page {source.page}</span>
      </summary>
      <p>{source.snippet}</p>
    </details>
  );
}

export default function Message({ message }) {
  const { role, text, data } = message;
  const missing = data && !data.answerable;
  return (
    <div className={`message ${role} ${missing ? "missing" : ""}`}>
      <p>{text}</p>
      {data?.warning && <p className="warning">{data.warning}</p>}
      {data?.sources.length > 0 && (
        <div>
          <small>Sources (click to read)</small>
          {data.sources.map((s, i) => <Source key={i} source={s} />)}
        </div>
      )}
      {data?.confidence != null && data.answerable && (
        <small>Retrieval similarity: {data.confidence.toFixed(2)}</small>
      )}
    </div>
  );
}
