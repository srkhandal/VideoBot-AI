
from dotenv import load_dotenv

from core.analyzer import analyze_transcript
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.rag_engine import build_rag_chain, ask_question


load_dotenv()


def _format_list(items: list[str], empty_msg: str) -> str:
    if not items:
        return empty_msg

    return "\n".join(
        f"{i}. {item}" for i, item in enumerate(items, 1)
    )


def _format_action_items(items: list[dict]) -> str:
    if not items:
        return "No action items found."

    lines = []

    for i, item in enumerate(items, 1):
        task = item.get("task", "")
        owner = item.get("owner", "Not specified")
        deadline = item.get("deadline", "Not specified")

        lines.append(
            f"{i}. {task} (Owner: {owner}, Deadline: {deadline})"
        )

    return "\n".join(lines)


def run_pipeline(source: str) -> dict:
    print("Starting VideoBot AI...")

    # Step 1: Extract audio
    chunks = process_input(source)

    # Step 2: Transcribe and translate speech into English
    transcript = transcribe_all(
        chunks,
        language=None,
        task="translate",
    )

    print(f"Transcript preview: {transcript[:300]}")

    # Step 3: Analyze the English transcript
    analysis = analyze_transcript(transcript)

    # Step 4: Build RAG using the English transcript
    rag_chain = build_rag_chain(transcript)

    # Step 5: Return results
    return {
        "title": analysis["title"],
        "transcript": transcript,
        "summary": analysis["summary"],
        "action_items": analysis["action_items"],
        "key_decisions": analysis["key_decisions"],
        "open_questions": analysis["open_questions"],
        "rag_chain": rag_chain,
    }


if __name__ == "__main__":

    source = input("Enter YouTube URL or local file path: ").strip()

    result = run_pipeline(source)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")

    print(
        f"\nAction Items:\n"
        f"{_format_action_items(result['action_items'])}"
    )

    print(
        f"\nKey Decisions:\n"
        f"{_format_list(result['key_decisions'], 'No key decisions found.')}"
    )

    print(
        f"\nOpen Questions:\n"
        f"{_format_list(result['open_questions'], 'No open questions found.')}"
    )

    print("=" * 60)

    # Step 6: RAG chatbot
    rag_chain = result["rag_chain"]

    while True:
        question = input("\nYou (type 'exit' to quit): ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            break

        if question:
            print(
                f"Assistant: {ask_question(rag_chain, question, response_style='English')}"
            )
