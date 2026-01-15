import os
import json
import time
import hashlib
from openai import OpenAI, RateLimitError

# Initialize OpenAI Client
# Assumes OPENAI_API_KEY is set in environment variables
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=90.0
)

# Simple in-memory cache
# Key: Hash of the text chunk
# Value: Parsed JSON result
response_cache = {}

SYSTEM_PROMPT = """
You are a High-Precision Regulatory Reasoning Engine. Analyze the provided regulation text.
Your goal is to provide a comprehensive compliance analysis.

Output STRICTLY VALID JSON with the following structure:
{
    "executive_summary": "A professional, high-level summary of the covered section (approx 2 sentences).",
    "obligations": [
        {"title": "Short title of obligation", "description": "Detailed explanation of what must be done.", "priority": "High/Medium/Low"}
    ],
    "risks": [
        {"title": "Risk Name", "impact": "Business impact description", "severity": "Critical/High/Medium/Low"}
    ],
    "strategic_reasoning": "A paragraph explaining the logical connection between the text, the obligations derived, and the risks identified."
}
Do not include markdown formatting (like ```json). Just the raw JSON string.
"""

import tiktoken

def split_text(text, max_tokens=1000):
    """
    Splits text into chunks of approximately max_tokens.
    Uses tiktoken for accurate token counting.
    """
    # Load encoding for gpt-4o-mini (uses cl100k_base)
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
    except:
        encoding = tiktoken.get_encoding("gpt2") # Fallback

    tokens = encoding.encode(text)
    
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunks.append(encoding.decode(chunk_tokens))
    
    return chunks

def get_cache_key(text):
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def process_chunk(chunk):
    """
    Process a single chunk of text with OpenAI API.
    Handles caching and rate limit retries.
    """
    chunk_hash = get_cache_key(chunk)
    
    # Check Code
    if chunk_hash in response_cache:
        print(f"Cache hit for chunk {chunk_hash[:8]}")
        return response_cache[chunk_hash]

    retries = 3
    for attempt in range(retries):
        try:
            print(f"Processing chunk (Attempt {attempt + 1})...")
            
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": chunk}
                ],
                temperature=0, # Deterministic for regulatory tasks
                max_tokens=2000  # Increased limit to prevent JSON truncation
            )
            
            content = response.choices[0].message.content.strip()
            
            # Robust JSON extraction: Find the first '{' and the last '}' that form a valid object
            try:
                # Note: Python's standard 're' module does not support recursive matching for nested braces.
                # We stick to the robust substring method which works for 99% of LLM JSON outputs.
                
                start_idx = content.find('{')
                end_idx = content.rfind('}')
                
                if start_idx == -1 or end_idx == -1:
                    # Retry: Maybe the model outputted a list instead of an object?
                    start_list = content.find('[')
                    end_list = content.rfind(']')
                    if start_list != -1 and end_list != -1:
                         raise ValueError("Received a JSON List, expected a JSON Object.")
                    
                    raise ValueError("No JSON object found in response")
                
                json_str = content[start_idx:end_idx+1]
                
                # OPTIMIZATION: Advanced JSON Repair
                # Fix unescaped newlines inside strings using regex
                # This finds strings "..." and replaces newlines inside them
                def replace_newlines_in_string(match):
                    return match.group(0).replace('\n', '\\n').replace('\r', '')

                import re
                # Pattern finds double-quoted strings, handling escaped quotes
                json_str = re.sub(r'"(?:[^"\\]|\\.)*"', replace_newlines_in_string, json_str)
                
                data = json.loads(json_str)

            except (json.JSONDecodeError, ValueError) as e:
                print(f"JSON Parsing Error: {e} \nContent: {content[:200]}") # Debug log
                
                # Fallback if text is not valid JSON
                data = {
                    "executive_summary": "Analysis failed due to format error.",
                    "obligations": [{"title": "Error", "description": "Could not parse JSON response", "priority": "High"}],
                    "risks": [],
                    "strategic_reasoning": "Raw output: " + content[:100] + "..."
                }

            # Cache the successful result
            response_cache[chunk_hash] = data
            return data

        except RateLimitError:
            print("Rate limit reached. Waiting before retry...")
            if attempt < retries - 1:
                time.sleep(5 * (attempt + 1)) # Exponential backoff: 5s, 10s...
            else:
                return {
                    "executive_summary": "Analysis halted due to rate limits.",
                    "obligations": [{"title": "Rate Limit Exceeded", "description": "Please try again later.", "priority": "Critical"}],
                    "risks": [],
                    "strategic_reasoning": "The API rate limit was reached."
                }
        except Exception as e:
            print(f"Error processing chunk: {e}")
            return {
                "executive_summary": "System error occurred.",
                "obligations": [{"title": "System Error", "description": str(e), "priority": "High"}],
                "risks": [],
                "strategic_reasoning": "An unexpected error occurred."
            }
            
    return None
