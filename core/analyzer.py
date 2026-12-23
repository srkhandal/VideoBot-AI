

from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter


MODEL_NAME = "qwen2.5:3b"


# Structured output models
class ActionItem(BaseModel):
    task: str
    owner: str = "Not specified"
    deadline: str = "Not specified"


class TranscriptAnalysis(BaseModel):
    title: str = Field(
        description="Short professional meeting title in English, maximum 8 words"
    )
    summary: str = Field(
        description="Concise bullet-point meeting summary written in English"
    )
    action_items: list[ActionItem] = Field(default_factory=list)
    key_decisions: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


def get_llm(temperature: float = 0.2) -> ChatOllama:
    """Create a local Ollama chat model."""
    return ChatOllama(
        model=MODEL_NAME,
        temperature=temperature,
    )


def split_transcript(transcript: str) -> list[str]:
    """Split a long transcript into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )
    return splitter.split_text(transcript)


def _map_chunk_summaries(transcript: str) -> str:
    """Summarize long transcript chunks in English."""
    chunks = split_transcript(transcript)

    if len(chunks) == 1:
        return chunks[0]

    llm = get_llm(temperature=0.3)

    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert meeting summarizer. "
            "Summarize this portion of a meeting transcript concisely in clear English. "
            "Preserve important facts, decisions, names, and technical details."
        ),
        ("human", "{text}"),
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunk_summaries = [
        map_chain.invoke({"text": chunk})
        for chunk in chunks
    ]

    return "\n\n".join(chunk_summaries)


def analyze_transcript(transcript: str) -> dict:
    """
    Analyze a transcript and generate all results in English:
    title, summary, action items, key decisions, and open questions.
    """

    if not transcript or not transcript.strip():
        return {
            "title": "Untitled Meeting",
            "summary": "",
            "action_items": [],
            "key_decisions": [],
            "open_questions": [],
        }

    # Prepare transcript for analysis
    source_text = (
        transcript
        if len(transcript) <= 6000
        else _map_chunk_summaries(transcript)
    )

    llm = get_llm(temperature=0.2)

    structured_llm = llm.with_structured_output(TranscriptAnalysis)

    # English-only analysis prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert meeting analyst.

            Analyze the provided meeting transcript and return structured data.

            IMPORTANT LANGUAGE RULE:
            - Write ALL output strictly in clear, professional English.
            - This applies to the title, summary, action items,
              key decisions, owners, deadlines, and open questions.
            - If the original transcript contains Hindi, Gujarati,
              or another language, express the extracted information in English.
            - Do not generate Hindi, Gujarati, Hinglish, or any other language.

            ANALYSIS REQUIREMENTS:

            1. Title:
               Generate a short, professional meeting title.
               Maximum 8 words.

            2. Summary:
               Generate a concise summary in bullet-point style.
               Include the most important discussion points.

            3. Action Items:
               Extract tasks that need to be completed.
               For each item, provide:
               - Task description
               - Owner (if mentioned, otherwise "Not specified")
               - Deadline (if mentioned, otherwise "Not specified")

            4. Key Decisions:
               Extract important decisions made during the meeting.

            5. Open Questions:
               Extract unresolved questions and topics requiring follow-up.

            IMPORTANT:
            - Do not invent information.
            - Stay grounded in the transcript.
            - If a category has no relevant information, return an empty list.
            - Preserve names, dates, numbers, and technical details accurately.
            """
        ),
        ("human", "{text}"),
    ])

    chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | prompt
        | structured_llm
    )

    result: TranscriptAnalysis = chain.invoke(source_text)

    return result.model_dump()
