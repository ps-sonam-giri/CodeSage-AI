"""RAG chain + shared LLM factory.

LLM priority: Gemini (GEMINI_API_KEY in env / Streamlit secrets) ->
Ollama local -> None (static-analyzer-only; callers handle None).
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from config import (
    GEMINI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    MAX_QUESTION_CHARS,
    get_gemini_api_key,
    llm_provider,
)

NO_LLM_MESSAGE = (
    "No LLM is configured, so AI explanations are unavailable. "
    "Static analysis (deterministic error detection and fixes) still works. "
    "To enable AI answers, set GEMINI_API_KEY (free from Google AI Studio) "
    "in Streamlit secrets / environment, or run Ollama locally."
)


def get_llm(max_output_tokens=512):
    """Return a LangChain LLM/chat model, or None in static-only mode."""
    provider = llm_provider()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=get_gemini_api_key(),
            temperature=0.0,
            max_output_tokens=max_output_tokens,
            max_retries=2,   # default 6 can hang + burn free-tier quota
            timeout=60,
        )
    if provider == "ollama":
        from langchain_ollama import OllamaLLM

        return OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.0,
            num_predict=max_output_tokens,
            num_ctx=4096 if max_output_tokens > 512 else 2048,
        )
    return None


_get_llm = get_llm


def _format_docs(docs):
    # 5 chunks x ~1000 chars by construction; cap anyway as a hard guard.
    return "\n\n---\n\n".join(doc.page_content for doc in docs)[:12000]


def build_rag_chain(retriever, prompt_template):
    llm = get_llm()
    if llm is None:
        return {"chain": None, "retriever": retriever}
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )
    chain = prompt | llm | StrOutputParser()
    return {"chain": chain, "retriever": retriever}


def run_chain(chain_bundle, query):
    if len(query) > MAX_QUESTION_CHARS:
        raise ValueError(f'Question is too long (limit {MAX_QUESTION_CHARS:,} characters).')
    chain = chain_bundle["chain"]
    retriever = chain_bundle["retriever"]
    source_docs = retriever.invoke(query) if retriever is not None else []
    if chain is None:
        result = NO_LLM_MESSAGE
        if source_docs:
            result += (
                "\n\nMost relevant code chunks found by retrieval are "
                "shown as sources below."
            )
        return {"result": result, "source_documents": source_docs}
    context = _format_docs(source_docs)
    result = chain.invoke({"context": context, "question": query})
    return {"result": result, "source_documents": source_docs}
