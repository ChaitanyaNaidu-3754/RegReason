import os
import time
from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APITimeoutError, AuthenticationError

# Load env vars
load_dotenv()

key = os.getenv("OPENAI_API_KEY")
print(f"API Key found: {'Yes' if key else 'No'} (Starts with: {key[:5] if key else 'None'})")

client = OpenAI(api_key=key, timeout=30.0)

print("\nAttempting simple API call to OpenAI...")
start_time = time.time()

try:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello, are you there?"}],
        max_tokens=10
    )
    print("\nSuccess!")
    print(f"Response: {response.choices[0].message.content}")
    print(f"Time taken: {time.time() - start_time:.2f} seconds")

except APITimeoutError:
    print("\nERROR: Request timed out.")
    print("Check your internet connection or try increasing the timeout further.")
except APIConnectionError as e:
    print(f"\nERROR: Could not connect to OpenAI API.\nDetails: {e}")
except AuthenticationError:
    print("\nERROR: Authentication failed. Please check your API key.")
except Exception as e:
    print(f"\nERROR: An unexpected error occurred: {type(e).__name__}")
    print(f"Details: {e}")
