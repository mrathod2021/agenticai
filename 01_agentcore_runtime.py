"""
01_agentcore_runtime.py
=======================
The SAME FAQ agent as 00, but packaged to run on **Amazon Bedrock AgentCore
Runtime** instead of your laptop.

The only real difference from 00 is the wrapper:
  * `BedrockAgentCoreApp()` turns this file into an HTTP microservice.
  * `@app.entrypoint` marks the function AgentCore calls for each request.
  * `app.run()` starts that server inside the container.

Everything else (CSV -> chunks -> FastEmbed -> FAISS -> tool-calling agent) is
identical to the local example.

Deploy + invoke (see README for full steps):
    agentcore configure -e 01_agentcore_runtime.py
    agentcore launch --env GROQ_API_KEY="$GROQ_API_KEY" --auto-update-on-conflict
    agentcore invoke '{"prompt": "Tell me about roaming activation"}'

NOTE: the deployed container does NOT read your local .env, so GROQ_API_KEY must
be injected at deploy time with `agentcore launch --env GROQ_API_KEY=...`.
"""

import csv
import os
from typing import List
from typing_extensions import TypedDict

# --- LangChain core building blocks (same as 00) ---
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import FastEmbedEmbeddings  # ONNX embeddings, no PyTorch
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain.agents import create_agent
from dotenv import load_dotenv

# --- Bedrock AgentCore runtime wrapper ---
from bedrock_agentcore.runtime import BedrockAgentCoreApp
# The AgentCore app object. It exposes the standard HTTP endpoints AgentCore
# expects and dispatches incoming requests to the @app.entrypoint function.
app = BedrockAgentCoreApp()

# Loads .env when running locally; harmless (and a no-op) in the deployed container.
_ = load_dotenv()


def load_faq_csv(path: str) -> List[Document]:
    """Read a (question, answer) CSV into LangChain Documents.

    Args:
        path: Path to a CSV file with 'question' and 'answer' columns.

    Returns:
        A list of Document objects, one per CSV row (text = "Q: ...\\nA: ...").
    """
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row["question"].strip()
            a = row["answer"].strip()
            docs.append(Document(page_content=f"Q: {q}\nA: {a}"))
    return docs


# --- Build the knowledge base (runs at container startup) ---
# NOTE: this happens when the module is imported, i.e. on every cold start of the
# runtime. FastEmbed downloads its ONNX model the first time, so the container
# needs outbound internet access (AgentCore network mode PUBLIC).
docs = load_faq_csv("./lauki_qna.csv")
emb = FastEmbedEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
chunks = splitter.split_documents(docs)
store = FAISS.from_documents(chunks, emb)


@tool
def search_faq(query: str) -> str:
    """Search the FAQ knowledge base for relevant information.
    Use this tool when the user asks questions about products, services, or policies.

    Args:
        query: The search query to find relevant FAQ entries

    Returns:
        Relevant FAQ entries that might answer the question
    """
    # Retrieve the 3 chunks whose embeddings are closest to the query.
    results = store.similarity_search(query, k=3)

    if not results:
        return "No relevant FAQ entries found."

    context = "\n\n---\n\n".join([
        f"FAQ Entry {i+1}:\n{doc.page_content}"
        for i, doc in enumerate(results)
    ])

    return f"Found {len(results)} relevant FAQ entries:\n\n{context}"


@tool
def search_detailed_faq(query: str, num_results: int = 5) -> str:
    """Search the FAQ knowledge base with more results for complex queries.
    Use this when the initial search doesn't provide enough information.

    Args:
        query: The search query
        num_results: Number of results to retrieve (default: 5)

    Returns:
        More comprehensive FAQ entries
    """
    # Same idea as search_faq, but returns more hits for broader coverage.
    results = store.similarity_search(query, k=num_results)

    if not results:
        return "No relevant FAQ entries found."

    context = "\n\n---\n\n".join([
        f"FAQ Entry {i+1}:\n{doc.page_content}"
        for i, doc in enumerate(results)
    ])

    return f"Found {len(results)} detailed FAQ entries:\n\n{context}"


@tool
def reformulate_query(original_query: str, focus_aspect: str) -> str:
    """Reformulate the query to focus on a specific aspect.
    Use this when you need to search for a different angle of the question.

    Args:
        original_query: The original user question
        focus_aspect: The specific aspect to focus on (e.g., "pricing", "activation", "troubleshooting")

    Returns:
        A reformulated query focused on the specified aspect
    """
    # Bias the search toward a specific aspect, then retrieve the top 3 hits.
    reformulated = f"{focus_aspect} related to {original_query}"
    results = store.similarity_search(reformulated, k=3)

    if not results:
        return f"No results found for aspect: {focus_aspect}"

    context = "\n\n---\n\n".join([
        f"Entry {i+1}:\n{doc.page_content}"
        for i, doc in enumerate(results)
    ])

    return f"Results for '{focus_aspect}' aspect:\n\n{context}"


# Tools + LLM + prompt + agent — identical wiring to the local example (00).
tools = [search_faq, search_detailed_faq, reformulate_query]

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")  # injected at deploy via `agentcore launch --env`
)

system_prompt = """You are a helpful FAQ assistant with access to a knowledge base.

Your goal is to answer user questions accurately using the available tools.

Guidelines:
1. Start by using the search_faq tool to find relevant information
2. If the initial search doesn't provide enough info, use search_detailed_faq for more results
3. If the query is complex, use reformulate_query to search different aspects
4. Synthesize information from multiple tool calls if needed
5. Always provide a clear, concise answer based on the retrieved information
6. If you cannot find relevant information, clearly state that

Think step-by-step and use tools strategically to provide the best answer."""

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt
)


# --- AgentCore entrypoint ---
@app.entrypoint
def agent_invocation(payload, context):
    """Handle one agent invocation inside the AgentCore runtime.

    AgentCore calls this function for every `agentcore invoke` / API request.

    Args:
        payload: The JSON body sent to the runtime, e.g. {"prompt": "..."}.
        context: AgentCore-supplied request context (session, request id, etc.).

    Returns:
        A JSON-serializable dict; here {"result": <agent's final answer>}.
    """
    print("Received payload:", payload)
    print("Context:", context)

    # Pull the user's question out of the request body (with a safe fallback).
    query = payload.get("prompt", "No prompt found in input")

    # Run the agent to completion and collect the message history.
    result = agent.invoke({"messages": [("human", query)]})

    print("Result:", result)

    # Return only the final assistant message content to the caller.
    return {"result": result['messages'][-1].content}


# Start the AgentCore HTTP server. This is the container's entry command
# (see the generated Dockerfile's CMD) and also lets you run it locally.
if __name__ == "__main__":
    app.run()
