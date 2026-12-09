"""Interactive entry point for the original Calder FAQ baseline."""

from pathlib import Path

if __package__:
    from src.retriever import FAQRetriever
else:
    from retriever import FAQRetriever


def main():
    data_path = Path(__file__).resolve().parents[1] / "data" / "faq_data.json"
    try:
        chatbot = FAQRetriever(data_path)
    except FileNotFoundError:
        print(f"FAQ data was not found at {data_path}.")
        return

    print("Calder Support FAQ")
    print("Ask about the service, or type 'quit' to leave.")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return
        if question.lower() in {"quit", "exit"}:
            print("Goodbye.")
            return
        if question:
            print(f"Calder: {chatbot.get_best_answer(question)}")


if __name__ == "__main__":
    main()
