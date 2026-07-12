"""
00_langgraph_agent.py
=====================
A local, self-contained FAQ agent built with LangChain + LangGraph.

This is the STARTER example — run it on your own machine, no AWS required.
It demonstrates the core Retrieval-Augmented Generation (RAG) pattern that the
later Bedrock AgentCore examples (01, 02) reuse:

    FAQ CSV  ->  Documents  ->  text chunks  ->  vector embeddings  ->  FAISS index

A tool-calling agent (a Groq-hosted LLM) then answers questions by searching
that index through three tools.

Run it locally:
    uv run 00_langgraph_agent.py

Requires GROQ_API_KEY in a local .env file (loaded via python-dotenv).
"""

import csv
import os
from typing import List
from typing_extensions import TypedDict

# --- LangChain core building blocks ---
from langchain_core.documents import Document          # a piece of text + optional metadata
from langchain_core.tools import tool                  # decorator: turn a function into an agent tool
from langchain_text_splitters import RecursiveCharacterTextSplitter  # splits long text into chunks

# --- Embeddings, LLM, and vector store ---
from langchain_community.embeddings import FastEmbedEmbeddings  # ONNX embeddings (no PyTorch; Intel-Mac friendly)
from langchain_groq import ChatGroq                    # chat model served by Groq
from langchain_community.vectorstores import FAISS     # in-memory similarity-search index

from dotenv import load_dotenv                         # load variables from .env into os.environ
from langchain.agents import create_agent              # build a ready-to-run tool-calling agent

# Load environment variables (e.g. GROQ_API_KEY) from the local .env file.
_ = load_dotenv()


def load_faq_csv(path: str) -> List[Document]:
    """Read a two-column (question, answer) CSV into LangChain Documents.

    Each row becomes one Document whose text is "Q: ...\\nA: ...". Keeping the
    question and answer together gives the embedding model useful context.

    Args:
        path: Path to a CSV file with 'question' and 'answer' columns.

    Returns:
        A list of Document objects, one per CSV row.
    """
    docs = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row["question"].strip()
            a = row["answer"].strip()
            docs.append(Document(page_content=f"Q: {q}\nA: {a}"))
    return docs


# --- Build the knowledge base (runs once when this module is imported) ---
# 1) Load the FAQ rows as Documents.
docs = load_faq_csv("./lauki_qna.csv")
# 2) Create the embedding model. FastEmbed downloads a small ONNX model on first
#    use and turns text into vectors entirely on-device (no API calls, no torch).
emb = FastEmbedEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)
# 3) Split documents into <=500-char chunks so each vector stays focused.
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=0)
chunks = splitter.split_documents(docs)
# 4) Embed every chunk and store the vectors in a FAISS index for fast search.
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

    # Join the hits into a single readable block for the LLM to reason over.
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
    # Same as search_faq but returns more hits (default 5) for broader coverage.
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
    # Bias the search toward a particular aspect, then retrieve the top 3 hits.
    reformulated = f"{focus_aspect} related to {original_query}"
    results = store.similarity_search(reformulated, k=3)

    if not results:
        return f"No results found for aspect: {focus_aspect}"

    context = "\n\n---\n\n".join([
        f"Entry {i+1}:\n{doc.page_content}"
        for i, doc in enumerate(results)
    ])

    return f"Results for '{focus_aspect}' aspect:\n\n{context}"


# The set of tools the agent is allowed to call.
tools = [search_faq, search_detailed_faq, reformulate_query]

# The LLM that drives the agent. gpt-oss-20b is an open model hosted by Groq.
# temperature=0 makes answers deterministic; the key is read from GROQ_API_KEY.
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# System prompt: the standing instructions that shape how the agent behaves and
# when it should reach for each tool.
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

# create_agent wires model + tools + prompt into a LangGraph agent that can
# reason, call tools in a loop, and produce a final answer.
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt
)

# When run directly (`uv run 00_langgraph_agent.py`), ask one sample question
# and print the agent's final answer.
if __name__ == "__main__":
    result = agent.invoke(
        {"messages": [("human", "Explain roaming activation.")]})
    print(result['messages'][-1].content)
