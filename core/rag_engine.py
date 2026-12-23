import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from core.vector_store import build_vector_store, load_vector_store, get_retriever

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

STYLE_INSTRUCTIONS = {
    "Hinglish": (
        "Reply in natural Hinglish (Hindi written in Roman/Latin script mixed with "
        "common English terms), strictly grounded in the provided transcript context."
    ),
    "Hindi": (
        "Reply in clear Hindi (Devanagari script), strictly grounded in the "
        "provided transcript context."
    ),
    "English": (
        "Reply in clear English, strictly grounded in the provided transcript context."
    ),
    "Match question": (
        "Reply in the same language or style as the user's question, strictly "
        "grounded in the provided transcript context."
    ),
}

SYSTEM_TEMPLATE = """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Response style instruction: {style_instruction}

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}"""


def get_llm(temperature: float = 0.3) -> ChatOllama:
    """Create a local Ollama chat model."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        temperature=temperature,
    )


def format_docs(docs) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def _create_rag_chain(vector_store, k: int = 4):
    retriever = get_retriever(vector_store, k=k)
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        ("human", "{question}"),
    ])

    return (
        {
            "context": RunnableLambda(lambda x: x["question"])
            | retriever
            | RunnableLambda(format_docs),
            "question": RunnableLambda(lambda x: x["question"]),
            "style_instruction": RunnableLambda(
                lambda x: x.get(
                    "style_instruction", STYLE_INSTRUCTIONS["Match question"]
                )
            ),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def build_rag_chain(transcript: str, k: int = 4):
    """Build a new vector store from transcript and return the LCEL RAG chain."""
    vector_store = build_vector_store(transcript)
    return _create_rag_chain(vector_store, k=k)


def load_rag_chain(k: int = 4):
    """Load an existing persisted vector store and return the LCEL RAG chain."""
    vector_store = load_vector_store()
    return _create_rag_chain(vector_store, k=k)


def ask_question(
    rag_chain,
    question: str,
    response_style: str = "Match question",
) -> str:
    """Ask a grounded question with an optional Hinglish/Hindi/English style."""
    if not question or not question.strip():
        return "Please enter a question."

    style_instruction = STYLE_INSTRUCTIONS.get(
        response_style, STYLE_INSTRUCTIONS["Match question"]
    )
    payload = {
        "question": question.strip(),
        "style_instruction": style_instruction,
    }
    return rag_chain.invoke(payload)