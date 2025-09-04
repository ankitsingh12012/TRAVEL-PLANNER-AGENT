import uvicorn
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
import os
import datetime
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
import re

# ---------- Load environment variables ----------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY must be set")


# ---------- LLM Setup ----------
llm = ChatGoogleGenerativeAI(provider="google", model="gemini-2.0-flash", api_key=GEMINI_API_KEY)

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- FastAPI Setup ----------
app = FastAPI(title="AI Guide Agent", version="2.1.1")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------- Request Models ----------

# New request model for prompt-based input
class PromptRequest(BaseModel):
    prompt: str

# ---------- Prompt Templates ----------
itinerary_prompt_template = PromptTemplate(
    input_variables=["destination", "check_in_date", "check_out_date", "flights_data", "hotels_data", "preferences"],
    template="""
You are an AI travel guide. Your task is to create a day-by-day itinerary for a user visiting {destination} from {check_in_date} to {check_out_date}.
Flight details:
{flights_data}

Hotel options:
{hotels_data}

User Preferences:
{preferences}

Be detailed, user-friendly, and helpful.
Use bullet points (- or •) for activities per day.
"""
)

tourism_prompt_template = PromptTemplate(
    input_variables=["destination", "duration_days", "interests", "budget"],
    template="""
You are a highly specialized local tourism expert. For a {duration_days}-day trip to {destination}, provide:
- A list of must-visit places, with a brief note on what makes each place special or unique.
- Restaurant and cafe recommendations: For each, mention its specialty, the best food item to try, and why it's recommended.
- Unique local experiences, events, or hidden gems that match the user's interests and budget.
- Cultural activities and tips (e.g., best time to visit, reservation advice, local etiquette).
User's interests: {interests}
Budget: {budget}
Make the recommendations detailed, personalized, and actionable.
"""
)


# ---------- Routes ----------
@app.get("/")
async def root():
    return {
        "name": "Guide Agent API",
        "version": "2.1.1",
        "endpoints": [
            {"path": "/generate_itinerary/", "method": "POST", "description": "Generate itinerary"},
            {"path": "/tourism_recommendations/", "method": "POST", "description": "Tourism recommendations"},
            {"path": "/health/", "method": "GET", "description": "Health check"}
        ]
    }
    

def extract_itinerary_fields(prompt: str):
    # Simple regex-based extraction for demo purposes
    fields = {
        "destination": None,
        "check_in_date": None,
        "check_out_date": None,
        "flights_data": None,
        "hotels_data": None,
        "preferences": {},
    }
    # Patterns for each field
    patterns = {
        "destination": r"destination\s*[:=\-]?\s*([\w\s]+)",
        "check_in_date": r"check[_\- ]in[_\- ]date\s*[:=\-]?\s*([\w\-]+)",
        "check_out_date": r"check[_\- ]out[_\- ]date\s*[:=\-]?\s*([\w\-]+)",
        "flights_data": r"flights?_data\s*[:=\-]?\s*([\w\s,\-:]+)",
        "hotels_data": r"hotels?_data\s*[:=\-]?\s*([\w\s,\-:]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, prompt, re.IGNORECASE)
        if m:
            fields[key] = m.group(1).strip()
    # Preferences (optional, as JSON-like or comma-separated)
    pref_match = re.search(r"preferences?\s*[:=\-]?\s*([\{\[].*[\}\]])", prompt, re.IGNORECASE)
    if pref_match:
        try:
            import json
            fields["preferences"] = json.loads(pref_match.group(1))
        except Exception:
            pass
    return fields

@app.post("/generate_itinerary/")
async def generate_itinerary(request: PromptRequest):
    # Extract fields from prompt
    fields = extract_itinerary_fields(request.prompt)
    required_fields = ["destination", "check_in_date", "check_out_date", "flights_data", "hotels_data"]
    missing_fields = [f for f in required_fields if not fields.get(f)]
    if missing_fields:
        return {
            "step": "prompt",
            "prompt": f"Please provide the following details: {', '.join(missing_fields)}",
            "missing_fields": missing_fields
        }
    # All required info present, generate output
    try:
        chain = itinerary_prompt_template | llm
        result = chain.invoke(fields)
        output = result.content if hasattr(result, "content") else str(result)
        # Try to extract places and add URLs (simple heuristic: look for lines with place names)
        itinerary_lines = output.split('\n')
        enriched = []
        for line in itinerary_lines:
            match = re.search(r'- (.+?)(:|\.|,|$)', line)
            if match:
                place = match.group(1).strip()
                url = f"https://www.google.com/search?q={place.replace(' ', '+')}+{fields['destination'].replace(' ', '+')}"
                enriched.append(f"{line} [More Info]({url})")
            else:
                enriched.append(line)
        enriched_output = '\n'.join(enriched)
        return {
            "step": "output",
            "itinerary": enriched_output
        }
    except Exception as e:
        logger.error("Itinerary generation failed", exc_info=e)
        raise HTTPException(status_code=500, detail=str(e))


def extract_tourism_fields(prompt: str):
    fields = {
        "destination": None,
        "duration_days": None,
        "interests": [],
        "budget": "medium",
    }
    patterns = {
        "destination": r"destination\s*[:=\-]?\s*([\w\s]+)",
        "duration_days": r"duration[_\- ]days?\s*[:=\-]?\s*(\d+)",
        "budget": r"budget\s*[:=\-]?\s*([\w]+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, prompt, re.IGNORECASE)
        if m:
            fields[key] = m.group(1).strip()
    # Interests (comma-separated)
    interests_match = re.search(r"interests?\s*[:=\-]?\s*([\w\s,]+)", prompt, re.IGNORECASE)
    if interests_match:
        interests = [i.strip() for i in interests_match.group(1).split(',') if i.strip()]
        fields["interests"] = interests
    # Convert duration_days to int if present
    if fields["duration_days"]:
        try:
            fields["duration_days"] = int(fields["duration_days"])
        except Exception:
            fields["duration_days"] = None
    return fields

@app.post("/tourism_recommendations/")
async def tourism_recommendations(request: PromptRequest):
    fields = extract_tourism_fields(request.prompt)
    required_fields = ["destination", "duration_days"]
    missing_fields = [f for f in required_fields if not fields.get(f)]
    if missing_fields:
        return {
            "step": "prompt",
            "prompt": f"Please provide the following details: {', '.join(missing_fields)}",
            "missing_fields": missing_fields
        }
    try:
        chain = tourism_prompt_template | llm
        result = chain.invoke(fields)
        output = result.content if hasattr(result, "content") else str(result)
        lines = output.split('\n')
        enriched = []
        for line in lines:
            match = re.search(r'- (.+?)(:|\.|,|$)', line)
            if match:
                place = match.group(1).strip()
                url = f"https://www.google.com/search?q={place.replace(' ', '+')}+{fields['destination'].replace(' ', '+')}"
                enriched.append(f"{line} [More Info]({url})")
            else:
                enriched.append(line)
        enriched_output = '\n'.join(enriched)
        return {
            "step": "output",
            "recommendations": enriched_output
        }
    except Exception as e:
        logger.error("Tourism recommendation failed", exc_info=e)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health/")
async def health():
    return {"status": "healthy", "message": "Guide Agent is running"}

if __name__ == "__main__":
    logger.info("Starting Guide Agent on port 8003")
    uvicorn.run(app, host="0.0.0.0", port=8003)
