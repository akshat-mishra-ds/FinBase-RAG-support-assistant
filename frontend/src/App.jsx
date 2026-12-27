import { useEffect, useRef, useState } from "react";
import { askQuestion, resetChat } from "./api.js";
import Message from "./Message.jsx";

const SUGGESTIONS = [
  "What is the minimum fixed deposit amount?",
  "My UPI payment failed but money was debited. What now?",
  "What are the personal loan foreclosure charges?",
  "What do I need for Video KYC?",
  "Does FinBase offer a 30-year home loan?",
];

const newId = () => Math.random().toString(36).slice(2);

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [conversationId, setConversationId] = useState(newId);
  const bottom = useRef(null);

  useEffect(() => {
  bottom.current?.scrollIntoView({ behavior: "smooth" });
}, [messages, loading]);

  async function send(question) {
    const text = question.trim();
    if (!text || loading) return;
    setMessages((m) => [...m, { role: "user", text }]);
    setInput("");
    setError("");
    setLoading(true);
    try {
      const data = await askQuestion(text, conversationId);
      setMessages((m) => [...m, { role: "assistant", text: data.answer, data }]);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    resetChat(conversationId).catch(() => {});
    setConversationId(newId());
    setMessages([]);
    setError("");
  }

  return (
    <main>
      <header>
        <div>
          <h1>FinBase Support</h1>
          <small>Answers from official FinBase policy documents</small>
        </div>
        <button onClick={reset} disabled={loading}>New chat</button>
      </header>

      <section className="chat" aria-live="polite">
        {messages.length === 0 && (
          <div className="suggestions">
            <h2>How can we help you?</h2>
            {SUGGESTIONS.map((q) => <button key={q} onClick={() => send(q)}>{q}</button>)}
          </div>
        )}
        {messages.map((m, i) => <Message key={i} message={m} />)}
        {loading && <div className="message assistant">Searching the policy documents…</div>}
        {error && <p className="warning" role="alert">{error}</p>}
        <div ref={bottom} />
      </section>

      <form onSubmit={(e) => { e.preventDefault(); send(input); }}>
        <input value={input} onChange={(e) => setInput(e.target.value)} maxLength={500}
               placeholder="Ask your question…" aria-label="Your question" />
        <button type="submit" disabled={loading || !input.trim()}>Send</button>
      </form>
    </main>
  );
}
