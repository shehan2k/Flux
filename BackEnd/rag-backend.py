# main.py
import requests
import trafilatura
from ddgs import DDGS
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2:1b"

app = FastAPI()

# CRITICAL: Allow your Next.js local server to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

# Use the exact same RAG helper methods (query_ollama, generate_search_query, etc.) here...
def query_ollama(prompt, system_prompt=""):
    payload = {"model": LLM_MODEL, "prompt": prompt, "system": system_prompt, "stream": False, "options": {"num_predict": 1024}}
    try: return requests.post(OLLAMA_URL, json=payload).json().get("response", "")
    except: return "Error connecting to Ollama"

def generate_search_query(user_input):
    system_instruction = "Convert the user input into an optimized, descriptive web search phrase. Return ONLY the phrase."
    return query_ollama(user_input, system_prompt=system_instruction).strip().replace('"', '')

def search_web_local(query):
    try:
        with DDGS() as ddgs:
            return [item['href'] for item in ddgs.text(query, max_results=3)]
    except: return []

def scrape_url(url):
    try:
        downloaded = trafilatura.fetch_url(url)
        return trafilatura.extract(downloaded)[:1500] if downloaded else ""
    except: return ""

@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    search_query = generate_search_query(request.message)
    urls = search_web_local(search_query)
    
    scraped_chunks = [f"Source ({url}):\n{scrape_url(url)}" for url in urls if scrape_url(url)]
    context = "\n\n".join(scraped_chunks) if scraped_chunks else "No live web data found."
    
    final_prompt = f"""
        CONTEXT FROM THE LIVE INTERNET:
        {context}

        USER QUESTION: {request.message}

        TASK: Read the live internet context data above. Answer the user's question using ONLY that information. If the context states the current president, name them directly. Do not talk about your knowledge cutoff. Keep the answer brief and factual.
        """
    answer = query_ollama(final_prompt, system_prompt="You are a strict factual AI helper. Your sole task is to answer the user's current question "
                                                        "using the provided Web Context. Do not bring up topics, names, or instructions from previous "
                                                        "unrelated questions. Answer directly and concisely.")
    
    return {"optimized_query": search_query, "sources": urls, "answer": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)