import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Send
import chromadb
from openai import OpenAI

from agent.state import AgentState

load_dotenv()

from config import COMPANIES, TOP_K, EMBEDDING_MODEL, GENERATION_MODEL, CRITIC_MODEL

VECTORSTORE_DIR = os.path.join(os.path.dirname(__file__), "..", "vectorstore")
TICKERS = list(COMPANIES.keys())

openai_client = OpenAI(api_key=os.getenv("api_key"))
chroma_client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
collection = chroma_client.get_or_create_collection("sec_filings")

# we use two different models: one for answering RAG-powered user questions, one for checking the accuracy of RAG
llm = ChatOpenAI(model=GENERATION_MODEL, api_key=os.getenv("api_key"))
critic_llm = ChatOpenAI(model=CRITIC_MODEL, api_key=os.getenv("api_key"))


# checks if the question is finance-related before entering the pipeline
def guardrail_node(state: AgentState) -> dict:
    question = state["messages"][0].content
    prompt = HumanMessage(content=(
        f"Is the following question related to finance, financial analysis, company performance, "
        f"SEC filings, risk factors, or investment research?\n\n"
        f"Question: {question}\n\n"
        f"Reply with exactly YES or NO."
    ))
    response = llm.invoke([prompt])
    return {"is_finance": response.content.strip().upper().startswith("YES")}


def after_guardrail_router(state: AgentState) -> str:
    return "company_detector" if state.get("is_finance") else "rejection"


# identifies which configured companies are relevant to the question
def company_detector_node(state: AgentState) -> dict:
    question = state["messages"][0].content
    prompt = HumanMessage(content=(
        f"The following companies are available: {', '.join(TICKERS)}.\n\n"
        f"Which of these companies are relevant to answer this question?\n"
        f"Question: {question}\n\n"
        f"Reply with only the ticker symbols that are relevant, comma-separated. "
        f"If the question is general or applies to all companies, return all tickers. "
        f"Example: NVDA,AMD"
    ))
    response = llm.invoke([prompt])
    mentioned = [t.strip().upper() for t in response.content.split(",")]
    relevant = [t for t in mentioned if t in TICKERS]
    return {"relevant_tickers": relevant if relevant else TICKERS}


# rejects non-finance questions
def rejection_node(_: AgentState) -> dict:
    return {"messages": [HumanMessage(content="I can only answer questions related to finance and SEC filings. Please ask something about company performance, risk factors, revenue, or similar topics.")]}


# this node starts a parallel flow where documents chunks similar to the query are fetched for relevant companies only
def planner_node(state: AgentState) -> list[Send]:
    return [
        Send("retriever", {**state, "target_company": ticker})
        for ticker in state["relevant_tickers"]
    ]


# converts text query into embeddings and query similar chunks from ChromaDB
def retriever_node(state: AgentState) -> dict:
    query = state["messages"][0].content
    ticker = state["target_company"]

    query_embedding = openai_client.embeddings.create(
        input=[query], model=EMBEDDING_MODEL
    ).data[0].embedding

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        where={"ticker": ticker},
    )

    chunks = results["documents"][0]
    formatted = "\n\n".join([f"[{ticker}]: {chunk}" for chunk in chunks])
    return {"retrieved_docs": [formatted]}


# aggregates all the fetched chunks together
def aggregator_node(state: AgentState) -> dict:
    context = "\n\n---\n\n".join(state["retrieved_docs"])
    question = state["messages"][0].content
    message = HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")
    return {"messages": [message]}


# invokes the llm with the RAG updated query
def agent_node(state: AgentState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# checks whether the agent's answer is grounded in the retrieved chunks per company
# we need to use another model, since the one used for answering is biased towards confirming
def critic_node(state: AgentState) -> dict:
    answer = state["messages"][-1].content
    question = state["messages"][0].content
    verdict = {}

    for doc in state["retrieved_docs"]:
        ticker = doc.split("]")[0].replace("[", "").strip()
        prompt = HumanMessage(content=(
            f"Question: {question}\n\n"
            f"Context from {ticker}:\n{doc}\n\n"
            f"Answer: {answer}\n\n"
            f"Is the part of the answer relating to {ticker} fully supported by the context above? "
            f"Reply with exactly GROUNDED or UNGROUNDED, followed by a one sentence reason."
        ))
        response = critic_llm.invoke([prompt])
        verdict[ticker] = response.content

    return {"verdict": verdict}


# rewrites the query if the critic node states RAG retrieved unuseful chunks to improve retrieval
def query_rewriter_node(state: AgentState) -> dict:
    original_query = state["messages"][0].content
    ungrounded = [ticker for ticker, v in state["verdict"].items() if v.startswith("UNGROUNDED")]

    prompt = HumanMessage(content=(
        f"The following question was used to search SEC 10-K filings but the answer was not fully grounded "
        f"in the retrieved documents for: {', '.join(ungrounded)}.\n\n"
        f"Original question: {original_query}\n\n"
        f"Rewrite this question using more precise financial and technical language that is likely to appear "
        f"in SEC filings. Return only the rewritten question, nothing else."
    ))
    response = llm.invoke([prompt])
    rewritten = response.content

    return {
        "messages": [HumanMessage(content=rewritten)],
        "retrieved_docs": None,
        "verdict": {},
        "retry_count": state["retry_count"] + 1,
    }


MAX_RETRIES = 2


# routes based on grounding verdicts and retry count
def after_critic_router(state: AgentState) -> str:
    all_ungrounded = all(v.startswith("UNGROUNDED") for v in state["verdict"].values())
    any_ungrounded = any(v.startswith("UNGROUNDED") for v in state["verdict"].values())

    if any_ungrounded and state["retry_count"] < MAX_RETRIES:
        return "rewrite"
    if all_ungrounded:
        return "ungrounded_response"
    return "end"


# returns an explanation when the answer could not be grounded after all retries
def ungrounded_response_node(state: AgentState) -> dict:
    question = state["messages"][0].content
    ungrounded = [t for t, v in state["verdict"].items() if v.startswith("UNGROUNDED")]
    message = (
        f"The available 10-K filings do not contain sufficient evidence to answer this question confidently.\n\n"
        f"The retrieved context for {', '.join(ungrounded)} did not support a grounded answer to: \"{question}\"\n\n"
        f"Try rephrasing your question or asking about a topic more directly covered in the filings, "
        f"such as risk factors, revenue trends, or competitive positioning."
    )
    return {"messages": [HumanMessage(content=message)]}
