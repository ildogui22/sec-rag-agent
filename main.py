from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from agent.graph import app

load_dotenv()


def run(question: str) -> dict:
    result = app.invoke({
        "messages": [HumanMessage(content=question)],
        "retrieved_docs": [],
        "target_company": "",
        "verdict": {},
        "retry_count": 0,
        "is_finance": False,
        "relevant_tickers": [],
    })
    return {
        "answer": result["messages"][-1].content,
        "verdict": result["verdict"],
    }


if __name__ == "__main__":
    questions = [
        "What are NVIDIA's main supply chain risks?",
        "Which company mentions competition from cloud providers as a risk?",
        "How did each company's revenue trend in their most recent fiscal year?",
    ]

    for question in questions:
        print(f"\nQ: {question}")
        result = run(question)
        print(f"A: {result['answer']}")
        print("Grounding verdicts:")
        for ticker, verdict in result["verdict"].items():
            print(f"  {ticker}: {verdict}")
        print("-" * 80)
