"""
Conversation memory store.

Keeps an in-memory list of (HumanMessage, AIMessage) tuples
that is passed to the chain as chat_history on each turn.
Provides helpers to display history and reset between sessions.
"""

from langchain.schema import HumanMessage, AIMessage


class ConversationStore:
    """Lightweight in-memory conversation history manager."""

    def __init__(self, max_turns: int = 10):
        """
        Args:
            max_turns: Maximum number of past turns to keep in context.
                       Older turns are dropped to stay within token limits.
        """
        self._history: list[tuple[HumanMessage, AIMessage]] = []
        self.max_turns = max_turns

    def add(self, human: str, ai: str) -> None:
        """Record a completed turn."""
        self._history.append((HumanMessage(content=human), AIMessage(content=ai)))
        # Rolling window — drop oldest turns beyond max_turns
        if len(self._history) > self.max_turns:
            self._history = self._history[-self.max_turns:]

    def get_history(self) -> list[tuple[HumanMessage, AIMessage]]:
        """Return history in the format expected by ConversationalRetrievalChain."""
        return self._history.copy()

    def reset(self) -> None:
        """Clear all conversation history."""
        self._history = []

    def print_history(self) -> None:
        """Print a formatted transcript of the conversation so far."""
        if not self._history:
            print("  (no conversation history yet)")
            return
        print("\n── Conversation History ──────────────────────────")
        for i, (human, ai) in enumerate(self._history, 1):
            print(f"\n[{i}] You  : {human.content}")
            print(f"    Agent: {ai.content}")
        print("──────────────────────────────────────────────────\n")

    def __len__(self) -> int:
        return len(self._history)
