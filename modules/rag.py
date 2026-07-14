from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from config import OLLAMA_MODEL


def _get_llm():
    return OllamaLLM(
        model=OLLAMA_MODEL,
        temperature=0.0,
        num_predict=512,    # cap output to 512 tokens — cuts response time ~50%
        num_ctx=2048,       # smaller context window — loads faster on CPU
    )


def _format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever, prompt_template: str):
    llm = _get_llm()
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )
    chain = prompt | llm | StrOutputParser()
    return {"chain": chain, "retriever": retriever}


def run_chain(chain_bundle: dict, query: str) -> dict:
    chain = chain_bundle["chain"]
    retriever = chain_bundle["retriever"]
    source_docs = retriever.invoke(query)
    context = _format_docs(source_docs)
    result = chain.invoke({"context": context, "question": query})
    return {"result": result, "source_documents": source_docs}
