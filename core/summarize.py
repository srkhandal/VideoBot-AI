# Deprecated: merged into core/analyzer.py
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter



def get_llm() -> ChatOllama:
    """Create a local Ollama chat model."""

    return ChatOllama(
        model="qwen2.5:3b",
        temperature=0.3,
    )


def split_transcript(transcript: str) -> list[str]:
    """Split a long transcript into smaller chunks that fit in the model."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,     # max characters per chunk
        chunk_overlap=200,   # shared characters between chunks so context isn't lost
    )
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    """Summarize a transcript: summarize each chunk, then combine those summaries."""
    llm = get_llm()

    # ---- MAP step: summarize each chunk separately ----
    map_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize this portion of a meeting transcript concisely."),
        ("human", "{text}"),
    ])
    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = [map_chain.invoke({"text": chunk}) for chunk in chunks]

    # Join all chunk summaries into one block of text
    combined = "\n\n".join(chunk_summaries)

    # ---- REDUCE step: merge the partial summaries into one final summary ----
    combine_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. Combine these partial summaries "
            "into one final professional meeting summary in bullet points.",
        ),
        ("human", "{text}"),
    ])

    # LCEL chain: the input string is wrapped into {"text": ...} for the prompt
    combine_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | combine_prompt
        | llm
        | StrOutputParser()
    )

    return combine_chain.invoke(combined)


def generate_title(transcript: str) -> str:
    """Generate a short meeting title from the start of the transcript."""
    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Based on the meeting transcript, generate a short professional meeting title "
            "(max 8 words). Only return the title, nothing else.",
        ),
        ("human", "{text}"),
    ])

    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | title_prompt
        | llm
        | StrOutputParser()
    )

    # Only the first 2000 characters are needed to understand the topic
    return title_chain.invoke(transcript[:2000])


# Quick test: run `python summarization.py` to test local Ollama summarization
if __name__ == "__main__":
    sample = (
        "Today we decided to launch the app on March 1st. "
        "Rahul will finish the backend by Friday. "
        "Priya will prepare the marketing material."
    )
    print("TITLE:", generate_title(sample))
    print("\nSUMMARY:\n", summarize(sample))