import requests
import json
import trafilatura
from ddgs import DDGS

# Configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2:1b"  # Updated to your lightweight model

def query_ollama(prompt, system_prompt=""):
    """Helper function with an expanded output token limit."""
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "system": system_prompt,
        "stream": False,
        "options": {
            "num_predict": 2048,  # Forces Ollama to allow much longer responses
            "temperature": 0.7    # Slightly higher creativity for detailed writing
        }
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        return response.json().get("response", "")
    except Exception as e:
        return f"Error connecting to Ollama: {e}"

def generate_search_query(user_input):
    """Step 1: Transform user input into an optimized web search query using Few-Shot examples."""
    system_instruction = (
        "You are a search engine query generator. Your job is to turn a casual user question "
        "into a focused, descriptive search engine keyword phrase. "
        "Do NOT return a single word if the question implies action, time, or news.\n\n"
        "EXAMPLES:\n"
        "User: did apple release something new recently?\n"
        "Query: Apple recent announcements product releases\n\n"
        "User: what happened in the F1 race this weekend?\n"
        "Query: Formula 1 race results latest weekend\n\n"
        "User: tell me about the transformer architecture\n"
        "Query: transformer architecture deep learning explained\n\n"
        "Now, convert the following user input into a query. Return ONLY the plain text search query, nothing else."
    )
    print("🤖 Optimizing search query...")
    optimized = query_ollama(user_input, system_prompt=system_instruction).strip()
    
    # Clean up any formatting quirks a 1B model might introduce
    cleaned_query = optimized.replace('"', '').replace("'", "").replace("Query:", "").strip()
    return cleaned_query

def search_web_local(query, num_results=3):
    """Step 2: Execute the search locally using the updated ddgs library syntax."""
    print(f"🔍 Searching the web for: '{query}'...")
    urls = []
    try:
        with DDGS() as ddgs:
            # FIX: Pass the query as a plain, positional argument first, 
            # and max_results explicitly as a keyword argument.
            results = ddgs.text(query, max_results=num_results)
            if results:
                urls = [item['href'] for item in results]
    except Exception as e:
        print(f"Search failed or rate-limited: {e}")
    return urls

def scrape_url(url):
    """Step 3: Scrape the text content from a URL, removing HTML junk."""
    print(f"📄 Scraping: {url}")
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded)
            return text if text else ""
    except Exception as e:
        print(f"Failed to scrape {url}: {e}")
    return ""

def main():
    # 1. Get user input
    user_question = input("Ask your local AI something: ")
    print("---")
    
    # 2. Rewrite query
    search_query = generate_search_query(user_question)
    
    # 3. Search the web locally
    urls = search_web_local(search_query, num_results=3)
    
    if not urls:
        print("❌ No search results found. Falling back to base LLM knowledge.")
        combined_context = "No live web data found."
    else:
        # 4. Scrape data from the URLs
        scraped_data = []
        for url in urls:
            content = scrape_url(url)
            if content:
                # CRITICAL FOR 1B MODEL: Keep chunks very small (approx 1200 characters)
                # Smaller models lose track of things if the context window gets crowded.
                scraped_data.append(f"Source ({url}):\n{content[:1200]}\n---")
        
        combined_context = "\n\n".join(scraped_data)
    
    # 5. Synthesize final answer
    print("\n🧠 Synthesizing a comprehensive, detailed answer...")
    final_prompt = f"""
    User Question: {user_question}
    
    Web Context:
    {combined_context}
    
    Instructions for a Comprehensive Essay:
    1. Start with an introductory summary paragraph.
    2. Write a detailed multi-paragraph breakdown covering all facts, details, numbers, and background information found in the Web Context.
    3. Conclude with a final summary paragraph.
    4. Make the output as long, exhaustive, and detailed as possible based on the text. Do not summarize heavily; explain thoroughly.
    """
    
    answer = query_ollama(final_prompt, system_prompt="You are an expert investigative journalist. Write long-form, highly detailed essays based on provided context.")
    print("\n📚 Final Answer:\n")
    print(answer)

    
if __name__ == "__main__":
    main()