from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from modules.static_analyzer import analyze, format_static_results
from modules.rag import build_rag_chain, run_chain
from utils.helpers import load_prompt
from config import OLLAMA_MODEL


def _review(prompt_template: str, code: str, filename: str, extra_instruction: str = "") -> dict:
    """
    Core review function.
    Runs static analysis first and passes results as context.
    The LLM performs its own full analysis — not restricted to static results.
    """
    static = analyze(code, filename)
    static_context = format_static_results(static, code.splitlines())

    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        temperature=0.0,
        num_predict=512,    # cap output to 512 tokens — cuts response time ~50%
        num_ctx=2048,       # smaller context window — loads faster on CPU
    )
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template,
    )
    chain = prompt | llm | StrOutputParser()

    question = f"{extra_instruction}\n\n{code}" if extra_instruction else code

    result = chain.invoke({"context": static_context, "question": question})
    return {"result": result, "source_documents": [], "static_analysis": static}


def review_code(retriever, code_snippet: str, filename: str = "snippet.py") -> dict:
    prompt_template = load_prompt("review_prompt.txt")
    return _review(prompt_template, code_snippet, filename)


def fix_code(retriever, code_snippet: str, issue_description: str = "", filename: str = "snippet.py") -> dict:
    prompt_template = load_prompt("fix_prompt.txt")
    hint = f"Known issue: {issue_description}\n\n" if issue_description else ""
    return _review(prompt_template, code_snippet, filename, extra_instruction=hint)


def review_all_files(retriever, docs: list) -> list:
    prompt_template = load_prompt("review_prompt.txt")
    results = []
    for doc in docs:
        filename = doc.metadata.get("source", "unknown")
        try:
            res = _review(prompt_template, doc.page_content, filename)
            results.append({
                "filename": filename,
                "result": res["result"],
                "source_documents": [],
                "static_analysis": res.get("static_analysis"),
                "error": None,
            })
        except Exception as e:
            results.append({
                "filename": filename,
                "result": "",
                "source_documents": [],
                "static_analysis": None,
                "error": str(e),
            })
    return results


def ask_about_code(retriever, question: str) -> dict:
    prompt_template = load_prompt("qa_prompt.txt")
    chain = build_rag_chain(retriever, prompt_template)
    return run_chain(chain, question)
