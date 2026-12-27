async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw new Error(response.status === 422
      ? "Please enter a question of up to 500 characters."
      : "The assistant is unavailable right now. Please try again.");
  }
  return response.json();
}

export const askQuestion = (question, conversationId) =>
  request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, conversation_id: conversationId }),
  });

export const resetChat = (conversationId) =>
  request(`/api/chat/${conversationId}`, { method: "DELETE" });
