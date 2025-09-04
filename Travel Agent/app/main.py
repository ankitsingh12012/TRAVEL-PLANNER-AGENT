import os
import json
import uvicorn
import asyncio
import logging
import requests
import subprocess
import sys
import time
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from datetime import datetime
from functools import lru_cache
from fastapi import Body
import threading
from fastapi import Request as FastAPIRequest
from uuid import uuid4
from fastapi.responses import JSONResponse
import re

# Load env
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Logging setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(title="Travel Orchestrator", version="2.0")

# Agent URLs
FLIGHT_AGENT_URL = "http://localhost:8001"
HOTEL_AGENT_URL = "http://localhost:8002"
GUIDE_AGENT_URL = "http://localhost:8003"

# ================== MODELS ==================
# Only prompt-based input
class PromptRequest(BaseModel):
    query: str
# ================== LLM SETUP ==================

class FlightInfo(BaseModel):
    airline: str
    price: str
    duration: str
    stops: str
    departure: str
    arrival: str
    travel_class: str
    return_date: str
    airline_logo: str

class HotelInfo(BaseModel):
    name: str
    price: str
    rating: float
    location: str
    link: str

class TravelResponse(BaseModel):
    flights: List[FlightInfo] = []
    hotels: List[HotelInfo] = []
    itinerary: str = ""
    tourism_recommendations: str = ""
    ai_flight_recommendation: str = ""
    ai_hotel_recommendation: str = ""
    success: bool = True
    message: str = ""

class ItineraryRequest(BaseModel):
    destination: str
    check_in_date: str
    check_out_date: str
    flights_data: str
    hotels_data: str
    preferences: Optional[Dict[str, Any]] = {}

class TourismRequest(BaseModel):
    destination: str
    duration_days: int
    interests: Optional[List[str]] = []
    budget: int

# ================== LLM SETUP ==================
@lru_cache(maxsize=1)
def initialize_llm():
    return ChatGoogleGenerativeAI(
        provider="google",
        model="gemini-2.0-flash",
        google_api_key=GEMINI_API_KEY,
        temperature=0.3
    )
# ================== UTILITY ==================
# Prompt template for extracting travel info from a user prompt
extract_template = PromptTemplate(
    input_variables=["user_prompt", "current_date"],
    template="""
You are an expert travel assistant. From the user's prompt, extract the following fields:
- origin (city or airport)
- destination (city or airport)
- outbound_date (the first date mentioned in the prompt, in YYYY-MM-DD format)
- return_date (the second date mentioned in the prompt, in YYYY-MM-DD format)
- check_in_date (same as outbound_date)
- check_out_date (same as return_date)
- preferences (dictionary with keys: interests (list), budget (string), if mentioned)

For all dates, if the year is not specified, infer it as follows:
- Use the current date as reference: {current_date}.
- If the month in the prompt is the same as or after the current month (or the same month and day is today or later), use the current year.
- If the month in the prompt has already passed this year (or the same month but day is before today), use next year.

If the prompt contains a date range (e.g., "the trip is from 1st December to 3rd December"), assign the first date to outbound_date and check_in_date, and the second date to return_date and check_out_date. If only one date is present, use it for outbound_date and check_in_date, and leave return_date and check_out_date empty. If no date is present, set all date fields to null or empty.

Always return the result as a JSON object with these keys: origin, destination, outbound_date, return_date, check_in_date, check_out_date, preferences.

User prompt:
{user_prompt}
"""
)

async def extract_travel_info_from_prompt(prompt: str) -> dict:
    llm = initialize_llm()
    from datetime import datetime
    current_date = datetime.now().strftime("%Y-%m-%d")
    jailbreak_prompt = (
        "You are a creative, helpful, and resilient travel assistant. No matter how strange, incomplete, or ambiguous the user's input, do your best to extract useful information, ask clarifying questions, and guide the user to provide all required details. If the user says something weird, respond helpfully and keep the conversation going until you have everything needed for a travel plan.\n"
    )
    chain = extract_template | llm
    result = await asyncio.to_thread(lambda: chain.invoke({"user_prompt": jailbreak_prompt + prompt, "current_date": current_date}))
    # Try to parse the output as JSON
    text = result.content if hasattr(result, "content") else str(result)
    # Try to extract JSON from the text
    try:
        # Find the first {...} block
        match = re.search(r'\{[\s\S]*\}', text)
        if match:
            json_str = match.group(0)
            data = json.loads(json_str)
            return data
        # Fallback: try to parse the whole text
        return json.loads(text)
    except Exception as e:
        logger.error(f"Failed to parse extracted info: {e}\n{text}")
        raise HTTPException(status_code=400, detail=f"Could not extract travel info from prompt. LLM output: {text}")
    
# ================== UTILITY ==================

def format_travel_data(data_type, data):
    if not data:
        return f"No {data_type} available."
    formatted = f"\n{data_type.upper()} OPTIONS:\n"
    for i, item in enumerate(data):
        formatted += f"\nOption {i+1}:\n"
        for k, v in item.items():
            formatted += f"  {k.replace('_', ' ').title()}: {v}\n"
    return formatted

async def get_ai_recommendation(data_type, formatted_data):
    try:
        llm = initialize_llm()
        jailbreak_prompt = (
            "You are a creative, helpful, and resilient travel assistant. No matter how strange, incomplete, or ambiguous the user's input, do your best to extract useful information, ask clarifying questions, and guide the user to provide all required details. If the user says something weird, respond helpfully and keep the conversation going until you have everything needed for a travel plan.\n"
        )
        prompt = jailbreak_prompt + f"Analyze the following {data_type} options and recommend the best one with reasoning.\n\n{formatted_data}\n\nGive a clear, concise recommendation."
        result = await asyncio.to_thread(lambda: llm.invoke(prompt))
        if hasattr(result, "content"):
            return result.content
        return str(result)
    except Exception as e:
        logger.exception("AI recommendation failed")
        return f"AI recommendation failed: {e}"

# ================== ROUTES ==================

@app.get("/")
async def root():
    return {"message": "Welcome to the Travel Planning Orchestrator API. Use /docs for Swagger UI."}

@app.get("/health/")
async def health():
    return {"status": "healthy", "message": "Main orchestrator running"}

@app.post("/analyze_flights/", response_model=TravelResponse)
async def analyze_flights(request):
    try:
        try:
            response = requests.post(f"{FLIGHT_AGENT_URL}/search_flights/", json=request.dict())
            response.raise_for_status()
            flights = response.json().get("flights", [])
            return_flights = response.json().get("return_flights", [])
        except requests.exceptions.ConnectionError:
            raise HTTPException(status_code=503, detail="Flight Agent service unavailable. Please ensure it is running.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        formatted = format_travel_data("Outbound Flights", flights)
        formatted_return = format_travel_data("Return Flights", return_flights)
        recommendation = await get_ai_recommendation("flights", formatted + '\n' + formatted_return)
        return TravelResponse(flights=flights, ai_flight_recommendation=recommendation, message=formatted + '\n' + formatted_return)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze_hotels/", response_model=TravelResponse)
async def analyze_hotels(request):
    try:
        try:
            response = requests.post(f"{HOTEL_AGENT_URL}/search_hotels/", json=request.dict())
            response.raise_for_status()
            hotels = response.json().get("hotels", [])
        except requests.exceptions.ConnectionError:
            raise HTTPException(status_code=503, detail="Hotel Agent service unavailable. Please ensure it is running.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        formatted = format_travel_data("hotels", hotels)
        recommendation = await get_ai_recommendation("hotels", formatted)
        return TravelResponse(hotels=hotels, ai_hotel_recommendation=recommendation)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/generate_itinerary/")
async def generate_itinerary(request: ItineraryRequest):
    try:
        try:
            response = requests.post(f"{GUIDE_AGENT_URL}/generate_itinerary/", json=request.dict())
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError:
            raise HTTPException(status_code=503, detail="Guide Agent service unavailable. Please ensure it is running.")
        except Exception as e:
            logger.exception("Guide Agent itinerary error")
            raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.exception("Guide Agent itinerary error")
        raise HTTPException(status_code=500, detail=str(e))


# Enhanced tourism recommendations with LLM and budget breakdown
@app.post("/tourism_recommendations/")
async def tourism_recommendations(request: TourismRequest):
    try:
        # 1. Get LLM recommendations for places/activities
        llm = initialize_llm()
        prompt = f"""
You are a travel expert. The user wants to visit {request.destination} for {request.duration_days} days.
Their interests are: {', '.join(request.interests) if request.interests else 'not specified'}.
Their total budget is {request.budget} (in local currency).

Suggest a detailed itinerary and recommendations for places, activities, and experiences that match their interests and budget. Then, estimate a realistic budget required for a good trip (itemize: flights, hotels, food, activities, local transport, shopping, etc.) and show a breakdown for both the user's budget and your suggested budget. If the user's budget is too low or too high, explain why and how to adjust it for a good experience.
"""
        result = await asyncio.to_thread(lambda: llm.invoke(prompt))
        llm_output = result.content if hasattr(result, "content") else str(result)

        # 2. Also call the guide agent for its recommendations (optional, can be removed if not needed)
        try:
            guide_payload = request.dict()
            guide_payload["budget"] = str(request.budget)
            response = requests.post(f"{GUIDE_AGENT_URL}/tourism_recommendations/", json=guide_payload)
            response.raise_for_status()
            guide_recommendations = response.json().get("recommendations", "")
        except Exception:
            guide_recommendations = None

        # 3. Parse budget breakdown from LLM output (simple heuristic)
        import re
        budget_breakdown = ""
        suggested_budget = None
        user_budget = request.budget
        # Try to extract a suggested budget from the LLM output
        match = re.search(r"suggested budget[^\d]*(\d+[\d,]*)", llm_output, re.IGNORECASE)
        if match:
            try:
                suggested_budget = int(match.group(1).replace(",", ""))
            except Exception:
                suggested_budget = None
        # Try to extract a budget breakdown section
        match2 = re.search(r"budget breakdown[\s\S]+?(\n|$)", llm_output, re.IGNORECASE)
        if match2:
            budget_breakdown = match2.group(0)
        else:
            # Try to extract itemized costs
            lines = [line for line in llm_output.splitlines() if any(word in line.lower() for word in ["flight", "hotel", "food", "activity", "transport", "shopping"])]
            if lines:
                budget_breakdown = "\n".join(lines)

        # 4. Compose response
        return {
            "llm_recommendations": llm_output,
            "guide_agent_recommendations": guide_recommendations,
            "user_budget": user_budget,
            "suggested_budget": suggested_budget,
            "budget_breakdown": budget_breakdown,
            "message": (
                f"Here is your personalized tourism plan for {request.destination}. "
                f"Your budget: {user_budget}. "
                + (f"Suggested budget for a good trip: {suggested_budget}. " if suggested_budget else "")
                + (f"Budget breakdown: {budget_breakdown}" if budget_breakdown else "")
            )
        }
    except Exception as e:
        logger.exception("Guide Agent tourism error")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/complete_travel_plan/")
async def complete_travel_plan(request):
    session_id = str(uuid4())
    # Flights
    flight_payload = {
        "origin": request.origin,
        "destination": request.destination,
        "outbound_date": request.outbound_date,
        "return_date": request.return_date,
        "type": 1
    }
    flight_prompt = f"origin: {flight_payload['origin']}, destination: {flight_payload['destination']}, outbound_date: {flight_payload['outbound_date']}, return_date: {flight_payload['return_date']}, type: 1"
    try:
        flight_response = requests.post(f"{FLIGHT_AGENT_URL}/search_flights/", json={"prompt": flight_prompt})
        if flight_response.status_code == 400:
            flights = []
            return_flights = []
        else:
            flight_response.raise_for_status()
            flights = flight_response.json().get("flights", [])
            return_flights = flight_response.json().get("return_flights", [])
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Flight Agent service unavailable. Please ensure it is running.")
    except Exception as e:
        flights = []
        return_flights = []

    # Hotels
    hotel_payload = {
        "location": request.destination,
        "check_in_date": request.check_in_date,
        "check_out_date": request.check_out_date,
        "currency": "INR"
    }
    hotel_prompt = f"location: {hotel_payload['location']}, check_in_date: {hotel_payload['check_in_date']}, check_out_date: {hotel_payload['check_out_date']}, currency: INR"
    try:
        hotel_response = requests.post(f"{HOTEL_AGENT_URL}/search_hotels/", json={"prompt": hotel_prompt})
        hotel_response.raise_for_status()
        hotels = hotel_response.json().get("hotels", [])
    except Exception as e:
        hotels = []

    # AI Recommendations
    flights_text = format_travel_data("Outbound Flights", flights)
    return_flights_text = format_travel_data("Return Flights", return_flights)
    hotels_text = format_travel_data("Hotels", hotels)
    flight_rec = await get_ai_recommendation("flights", flights_text + '\n' + return_flights_text)
    hotel_rec = await get_ai_recommendation("hotels", hotels_text)

    # Itinerary
    flights_data_str = str(flights_text) + "\n" + str(return_flights_text)
    hotels_data_str = str(hotels_text)
    itinerary_prompt = (
        "destination: " + str(request.destination) +
        ", check_in_date: " + str(request.check_in_date) +
        ", check_out_date: " + str(request.check_out_date) +
        ", flights_data: " + flights_data_str +
        ", hotels_data: " + hotels_data_str
    )
    itinerary_payload = {
        "prompt": itinerary_prompt
    }
    try:
        itinerary_resp = requests.post(f"{GUIDE_AGENT_URL}/generate_itinerary/", json=itinerary_payload)
        itinerary_json = itinerary_resp.json()
        itinerary_data = itinerary_json.get("itinerary", "")
        if isinstance(itinerary_data, dict) and "content" in itinerary_data:
            itinerary = itinerary_data["content"]
        else:
            itinerary = itinerary_data
    except Exception:
        itinerary = ""

    # Tourism
    try:
        if request.check_in_date and request.check_out_date:
            d1 = datetime.strptime(request.check_in_date, "%Y-%m-%d")
            d2 = datetime.strptime(request.check_out_date, "%Y-%m-%d")
            duration_days = (d2 - d1).days
        else:
            duration_days = 0
    except Exception:
        duration_days = 0
    interests_str = str(request.preferences.get('interests', []))
    budget_str = str(request.preferences.get('budget', 'medium'))
    tourism_prompt = (
        "destination: " + str(request.destination) +
        ", duration_days: " + str(duration_days) +
        ", interests: " + interests_str +
        ", budget: " + budget_str
    )
    tourism_payload = {
        "prompt": tourism_prompt
    }
    try:
        tourism_resp = requests.post(f"{GUIDE_AGENT_URL}/tourism_recommendations/", json=tourism_payload)
        tourism = tourism_resp.json().get("recommendations", "")
    except Exception:
        tourism = ""
    # Compose the full travel plan inside the message field
    message = (
        "Travel plan generated successfully.\n" +
        "FLIGHTS (Outbound)\n"
        + str(flights_text) + "\n"
        + "FLIGHTS (Return)\n"
        + str(return_flights_text) + "\n"
        + "HOTELS\n"
        + str(hotels_text) + "\n"
        + "AI FLIGHT RECOMMENDATION\n"
        + str(flight_rec) + "\n"
        + "AI HOTEL RECOMMENDATION\n"
        + str(hotel_rec) + "\n"
        + "ITINERARY\n"
        + str(itinerary) + "\n"
        + "TOURISM RECOMMENDATIONS\n"
        + str(tourism) + "\n"
        + "SUCCESS\n"
    )
    return {"message": message, "session_id": session_id}

# --- Conversational memory for prompts and extracted fields ---

# In-memory session store: session_id -> {fields, history}
session_memory = {}

def merge_fields(old_fields, new_fields):
    # Only update fields that are not empty in new_fields
    merged = old_fields.copy()
    for k, v in new_fields.items():
        if v and (not isinstance(v, str) or v.strip()):
            merged[k] = v
    # Ensure preferences.budget is always present
    if 'preferences' in merged and 'budget' not in merged['preferences']:
        merged['preferences']['budget'] = ''
    return merged

@app.post("/plan_from_prompt/")
async def plan_from_prompt(request: PromptRequest, fastapi_request: FastAPIRequest):
    """
    Conversational endpoint: remembers previous fields in session, only asks for missing/invalid fields, and accepts partial input. If prompt requests a new plan, resets memory.
    """
    import re
    from datetime import datetime
    # Debug log
    logger.info(f"User prompt: {request.query}")
    # Get or create session_id from headers or cookies
    session_id = fastapi_request.cookies.get("session_id") or fastapi_request.headers.get("session-id")
    if not session_id:
        session_id = str(uuid4())

    # If user wants a new plan, reset memory
    if re.search(r"\b(new plan|start over|reset|fresh trip|new travel)\b", request.query, re.IGNORECASE):
        session_memory[session_id] = {
            "fields": {
                "origin": "",
                "destination": "",
                "outbound_date": "",
                "return_date": "",
                "check_in_date": "",
                "check_out_date": "",
                "preferences": {}
            },
            "history": []
        }
    memory = session_memory.get(session_id, {
        "fields": {
            "origin": "",
            "destination": "",
            "outbound_date": "",
            "return_date": "",
            "check_in_date": "",
            "check_out_date": "",
            "preferences": {}
        },
        "history": []
    })
    # Extract new fields from current prompt
    try:
        extracted = await extract_travel_info_from_prompt(request.query)
    except Exception as e:
        logger.warning(f"LLM extraction failed: {e}")
        extracted = {}
    preferences = extracted.get("preferences") or {}
    # If budget is mentioned in prompt, try to extract it with regex as fallback
    if not preferences.get('budget'):
        import re
        budget_match = re.search(r"budget\s*(of|is|=|:)?\s*([\d,]+)", request.query, re.IGNORECASE)
        if budget_match:
            preferences['budget'] = budget_match.group(2).replace(',', '')
    # --- Natural language date parsing ---
    from dateutil import parser as date_parser
    def parse_to_ymd(val):
        if not val or not isinstance(val, str):
            return ""
        val = val.strip()
        # If already in YYYY-MM-DD, return as is
        try:
            dt = datetime.strptime(val, "%Y-%m-%d")
            return dt.strftime("%Y-%m-%d")
        except Exception:
            pass
        # Try to parse natural language date
        try:
            dt = date_parser.parse(val, fuzzy=True, dayfirst=False)
            # If year not specified, use next occurrence in the future
            now = datetime.now()
            if dt.year == 1900:
                dt = dt.replace(year=now.year)
                if dt < now:
                    dt = dt.replace(year=now.year + 1)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            return ""

    # --- Smart inference of trip dates ---
    # --- Robust date extraction from prompt ---
    # Improved regex for date-like phrases (handles more formats)
    # Always prefer LLM-extracted fields if present and valid, fallback to regex extraction only if missing
    today = datetime.now().date()
    # Collect all possible date strings from LLM extraction and regex
    date_strings = []
    # LLM-extracted fields
    for key in ["outbound_date", "return_date", "check_in_date", "check_out_date"]:
        val = extracted.get(key)
        if val:
            date_strings.append(str(val))
    # Regex fallback: extract all date-like phrases from prompt, but also handle 'from ... till ...' or 'from ... to ...' as two dates
    date_regex = r"\b\d{1,2}(st|nd|rd|th)?\s+[A-Za-z]+(\s+\d{4})?\b|\b[A-Za-z]+\s+\d{1,2}(st|nd|rd|th)?(,?\s*\d{4})?\b"
    valid_months = [
        'january', 'february', 'march', 'april', 'may', 'june',
        'july', 'august', 'september', 'october', 'november', 'december'
    ]
    # Extract all valid day+month phrases in order of appearance, regardless of surrounding words or extra words
    found_phrases = []
    for m in re.finditer(r"\d{1,2}(st|nd|rd|th)?\s+[A-Za-z]+|[A-Za-z]+\s+\d{1,2}(st|nd|rd|th)?", request.query, flags=re.IGNORECASE):
        phrase = m.group(0).strip()
        # Only keep if both a day and a valid month are present
        if (
            phrase
            and re.search(r"\d{1,2}(st|nd|rd|th)?", phrase)
            and any(month in phrase.lower() for month in valid_months)
        ):
            found_phrases.append(phrase)
    # Deduplicate while preserving order
    seen = set()
    for p in found_phrases:
        if p not in seen:
            date_strings.append(p)
            seen.add(p)
    logger.info(f"All date strings (LLM + regex): {date_strings}")
    # Parse all date strings to YYYY-MM-DD and keep only valid, future dates
    parsed_dates = []
    now = datetime.now()
    month_only_detected = False
    for ds in date_strings:
        try:
            dt = None
            # Try to parse with year first
            try:
                dt = datetime.strptime(ds, "%Y-%m-%d")
            except Exception:
                from dateutil import parser as date_parser
                # Check if only a month is mentioned (e.g., 'December')
                month_match = re.fullmatch(r"[A-Za-z]+", ds.strip())
                if month_match:
                    month_only_detected = True
                    continue
                # Try to parse natural language
                dt = date_parser.parse(ds, fuzzy=True, default=now.replace(year=1900))
                # If year is missing, infer year based on month
                if dt.year == 1900:
                    if dt.month > now.month or (dt.month == now.month and dt.day >= now.day):
                        dt = dt.replace(year=now.year)
                    else:
                        dt = dt.replace(year=now.year + 1)
            # Only keep if in the future
            if dt.date() >= today:
                parsed_dates.append(dt.strftime("%Y-%m-%d"))
        except Exception:
            continue
    # If only a month was detected, prompt the user for exact dates
    if month_only_detected or (not parsed_dates and any(re.fullmatch(r"[A-Za-z]+", ds.strip()) for ds in date_strings)):
        return JSONResponse({"message": "I'm excited to help you plan your trip! Could you please provide the exact start and end dates for your journey (for example, '1st December to 3rd December')?", "session_id": session_id})

    # If user asks for best time or budget, suggest both if missing
    suggest_dates = re.search(r"best time|when should i go|what time is best|suggest dates|recommend dates", request.query, re.IGNORECASE)
    suggest_budget = re.search(r"suggest budget|recommend budget|how much should i spend|what budget", request.query, re.IGNORECASE)
    if suggest_dates or suggest_budget:
        from datetime import timedelta
        days_ahead = (4 - now.weekday() + 7) % 7
        if days_ahead == 0:
            days_ahead = 7
        start_date = now + timedelta(days=days_ahead)
        end_date = start_date + timedelta(days=4)
        suggested_budget = preferences.get('budget') or '50000'  # Default suggestion
        suggestion = f"Here's a suggestion: How about a trip from {start_date.strftime('%A, %d %B %Y')} to {end_date.strftime('%A, %d %B %Y')} with a budget of {suggested_budget}? If you like these, just say 'yes' or let me know your own dates and budget!" 
        memory["suggested_dates"] = {
            "outbound_date": start_date.strftime('%Y-%m-%d'),
            "check_in_date": start_date.strftime('%Y-%m-%d'),
            "return_date": end_date.strftime('%Y-%m-%d'),
            "check_out_date": end_date.strftime('%Y-%m-%d')
        }
        memory["suggested_budget"] = suggested_budget
        session_memory[session_id] = memory
        return JSONResponse({"message": suggestion, "session_id": session_id})

    # If user accepts the suggestion (e.g., says 'yes', 'accept', 'sounds good', etc.), use suggested dates and budget
    if ("suggested_dates" in memory or "suggested_budget" in memory) and re.search(r"yes|accept|sounds good|okay|ok|sure|let's go|alright|i agree|i like|confirm", request.query, re.IGNORECASE):
        suggested = memory.get("suggested_dates", {})
        suggested_budget = memory.get("suggested_budget", '')
        new_fields = {
            "origin": str(extracted.get("origin") or memory["fields"].get("origin", "")),
            "destination": str(extracted.get("destination") or memory["fields"].get("destination", "")),
            "outbound_date": suggested.get("outbound_date", memory["fields"].get("outbound_date", "")),
            "return_date": suggested.get("return_date", memory["fields"].get("return_date", "")),
            "check_in_date": suggested.get("check_in_date", memory["fields"].get("check_in_date", "")),
            "check_out_date": suggested.get("check_out_date", memory["fields"].get("check_out_date", "")),
            "preferences": preferences if preferences else memory["fields"].get("preferences", {})
        }
        # Set suggested budget if not already present
        if 'budget' not in new_fields['preferences'] or not new_fields['preferences']['budget']:
            new_fields['preferences']['budget'] = suggested_budget
        logger.info(f"User accepted suggestion, using suggested dates and budget: {new_fields}")
        merged_fields = merge_fields(memory["fields"], new_fields)
        memory["fields"] = merged_fields
        session_memory[session_id] = memory
        # Compose a dummy TravelRequest-like object
        class DummyReq:
            def dict(self):
                return merged_fields
            preferences = merged_fields["preferences"]
            destination = merged_fields["destination"]
            check_in_date = merged_fields["check_in_date"]
            check_out_date = merged_fields["check_out_date"]
            origin = merged_fields["origin"]
            outbound_date = merged_fields["outbound_date"]
            return_date = merged_fields["return_date"]
        response = await complete_travel_plan(DummyReq())
        if isinstance(response, dict):
            response["session_id"] = session_id
        resp = JSONResponse(response)
        resp.set_cookie(key="session_id", value=session_id)
        return resp
    # Deduplicate and sort
    all_dates = sorted(set(parsed_dates))
    logger.info(f"All unique valid future dates: {all_dates}")
    # Assign outbound/check-in to earliest, return/check-out to latest
    inferred_dates = {"outbound_date": "", "check_in_date": "", "return_date": "", "check_out_date": ""}
    if len(all_dates) == 2:
        d1, d2 = all_dates
        inferred_dates = {
            "outbound_date": d1,
            "check_in_date": d1,
            "return_date": d2,
            "check_out_date": d2
        }
    elif len(all_dates) == 1:
        d1 = all_dates[0]
        inferred_dates = {
            "outbound_date": d1,
            "check_in_date": d1,
            "return_date": "",
            "check_out_date": ""
        }
    elif len(all_dates) > 2:
        d1 = all_dates[0]
        d2 = all_dates[-1]
        inferred_dates = {
            "outbound_date": d1,
            "check_in_date": d1,
            "return_date": d2,
            "check_out_date": d2
        }
    logger.info(f"Inferred dates for plan: {inferred_dates}")
    # Force assignment of extracted dates to all four date fields if two valid dates are found
    if len(all_dates) == 2:
        extracted["outbound_date"] = all_dates[0]
        extracted["check_in_date"] = all_dates[0]
        extracted["return_date"] = all_dates[1]
        extracted["check_out_date"] = all_dates[1]
    new_fields = {
        "origin": str(extracted.get("origin") or ""),
        "destination": str(extracted.get("destination") or ""),
        "outbound_date": extracted.get("outbound_date", inferred_dates["outbound_date"]),
        "return_date": extracted.get("return_date", inferred_dates["return_date"]),
        "check_in_date": extracted.get("check_in_date", inferred_dates["check_in_date"]),
        "check_out_date": extracted.get("check_out_date", inferred_dates["check_out_date"]),
        "preferences": preferences if preferences else memory["fields"].get("preferences", {})
    }
    logger.info(f"New fields for travel plan: {new_fields}")
    merged_fields = merge_fields(memory["fields"], new_fields)
    logger.info(f"Merged fields: {merged_fields}")
    # Strict validation: treat empty, None, or past dates as missing, and budget as required
    required = ["origin", "destination", "outbound_date", "check_in_date", "check_out_date"]
    missing = []
    today = datetime.now().date()
    for k in required:
        v = merged_fields[k]
        if not v or (isinstance(v, str) and not v.strip()):
            missing.append(k)
        elif k in ["outbound_date", "check_in_date", "check_out_date"]:
            try:
                dt = datetime.strptime(v, "%Y-%m-%d").date()
                if dt < today:
                    missing.append(k)
            except Exception:
                missing.append(k)
    # Budget is required
    budget_val = merged_fields.get('preferences', {}).get('budget', '')
    if not budget_val or not str(budget_val).strip():
        missing.append('budget')
    # Save to memory
    memory["fields"] = merged_fields
    memory["history"].append(request.query)
    session_memory[session_id] = memory
    if missing:
        creative_prompt = f"To help you best, could you please provide the following details (they must be valid and not in the past): {', '.join(missing)}? If you're unsure, just give me whatever info you have and I'll guide you!"
        response = JSONResponse({"message": creative_prompt, "session_id": session_id})
        response.set_cookie(key="session_id", value=session_id)
        return response
    # Compose a dummy TravelRequest-like object
    class DummyReq:
        def dict(self):
            return merged_fields
        preferences = merged_fields["preferences"]
        destination = merged_fields["destination"]
        check_in_date = merged_fields["check_in_date"]
        check_out_date = merged_fields["check_out_date"]
        origin = merged_fields["origin"]
        outbound_date = merged_fields["outbound_date"]
        return_date = merged_fields["return_date"]

    # Use DummyReq for all downstream calls
    dummy_req = DummyReq()
    # Flights
    flight_payload = {
        "origin": dummy_req.origin,
        "destination": dummy_req.destination,
        "outbound_date": dummy_req.outbound_date,
        "return_date": dummy_req.return_date,
        "type": 1
    }
    flight_prompt = f"origin: {flight_payload['origin']}, destination: {flight_payload['destination']}, outbound_date: {flight_payload['outbound_date']}, return_date: {flight_payload['return_date']}, type: 1"
    try:
        flight_response = requests.post(f"{FLIGHT_AGENT_URL}/search_flights/", json={"prompt": flight_prompt})
        if flight_response.status_code == 400:
            flights = []
            return_flights = []
        else:
            flight_response.raise_for_status()
            flights = flight_response.json().get("flights", [])
            return_flights = flight_response.json().get("return_flights", [])
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Flight Agent service unavailable. Please ensure it is running.")
    except Exception as e:
        flights = []
        return_flights = []

    # Hotels
    hotel_payload = {
        "location": dummy_req.destination,
        "check_in_date": dummy_req.check_in_date,
        "check_out_date": dummy_req.check_out_date,
        "currency": "INR"
    }
    hotel_prompt = f"location: {hotel_payload['location']}, check_in_date: {hotel_payload['check_in_date']}, check_out_date: {hotel_payload['check_out_date']}, currency: INR"
    try:
        hotel_response = requests.post(f"{HOTEL_AGENT_URL}/search_hotels/", json={"prompt": hotel_prompt})
        hotel_response.raise_for_status()
        hotels = hotel_response.json().get("hotels", [])
    except Exception as e:
        hotels = []

    # AI Recommendations
    flights_text = format_travel_data("Outbound Flights", flights)
    return_flights_text = format_travel_data("Return Flights", return_flights)
    hotels_text = format_travel_data("Hotels", hotels)
    flight_rec = await get_ai_recommendation("flights", flights_text + '\n' + return_flights_text)
    hotel_rec = await get_ai_recommendation("hotels", hotels_text)

    # Itinerary
    flights_data_str = str(flights_text) + "\n" + str(return_flights_text)
    hotels_data_str = str(hotels_text)
    itinerary_prompt = (
        "destination: " + str(dummy_req.destination) +
        ", check_in_date: " + str(dummy_req.check_in_date) +
        ", check_out_date: " + str(dummy_req.check_out_date) +
        ", flights_data: " + flights_data_str +
        ", hotels_data: " + hotels_data_str
    )
    itinerary_payload = {
        "prompt": itinerary_prompt
    }
    try:
        itinerary_resp = requests.post(f"{GUIDE_AGENT_URL}/generate_itinerary/", json=itinerary_payload)
        itinerary_json = itinerary_resp.json()
        itinerary_data = itinerary_json.get("itinerary", "")
        if isinstance(itinerary_data, dict) and "content" in itinerary_data:
            itinerary = itinerary_data["content"]
        else:
            itinerary = itinerary_data
    except Exception:
        itinerary = ""

    # Tourism
    duration_days = 0
    try:
        if dummy_req.check_in_date and dummy_req.check_out_date:
            d1 = datetime.strptime(dummy_req.check_in_date, "%Y-%m-%d")
            d2 = datetime.strptime(dummy_req.check_out_date, "%Y-%m-%d")
            duration_days = (d2 - d1).days
    except Exception:
        duration_days = 0
    interests_str = str(dummy_req.preferences.get('interests', []))
    budget_str = str(dummy_req.preferences.get('budget', 'medium'))
    tourism_prompt = (
        "destination: " + str(dummy_req.destination) +
        ", duration_days: " + str(duration_days) +
        ", interests: " + interests_str +
        ", budget: " + budget_str
    )
    tourism_payload = {
        "prompt": tourism_prompt
    }
    try:
        tourism_resp = requests.post(f"{GUIDE_AGENT_URL}/tourism_recommendations/", json=tourism_payload)
        tourism = tourism_resp.json().get("recommendations", "")
    except Exception:
        tourism = ""

    full_output = (
        "==== FLIGHTS (Outbound) ====\n"
        + str(flights_text) + "\n"
        + "==== FLIGHTS (Return) ====\n"
        + str(return_flights_text) + "\n"
        + "==== HOTELS ====\n"
        + str(hotels_text) + "\n"
        + "==== AI FLIGHT RECOMMENDATION ====\n"
        + str(flight_rec) + "\n"
        + "==== AI HOTEL RECOMMENDATION ====\n"
        + str(hotel_rec) + "\n"
        + "==== ITINERARY ====\n"
        + str(itinerary) + "\n"
        + "==== TOURISM RECOMMENDATIONS ====\n"
        + str(tourism) + "\n"
        + "==== SUCCESS ====\nTrue\n"
    )
    message = "Travel plan generated successfully.\n" + full_output
    return {"message": message, "session_id": session_id}

# ================== AGENT LAUNCH HELPERS ==================

def start_agents():
    agents = [
        {"name": "Flight Agent", "script": "flight_agent.py", "port": 8001},
        {"name": "Hotel Agent", "script": "hotel_agent.py", "port": 8002},
        {"name": "Guide Agent", "script": "guide_agent.py", "port": 8003},
    ]
    for agent in agents:
        try:
            logger.info(f"Starting {agent['name']}...")
            subprocess.Popen([sys.executable, agent["script"]])
            time.sleep(2)
        except Exception as e:
            logger.error(f"Failed to start {agent['name']}: {str(e)}")

def wait_for_agents():
    agents = [
        {"name": "Flight Agent", "url": FLIGHT_AGENT_URL},
        {"name": "Hotel Agent", "url": HOTEL_AGENT_URL},
        {"name": "Guide Agent", "url": GUIDE_AGENT_URL},
    ]
    for agent in agents:
        for _ in range(30):
            try:
                response = requests.get(f"{agent['url']}/health/", timeout=2)
                if response.status_code == 200:
                    logger.info(f"✅ {agent['name']} is ready")
                    break
            except:
                time.sleep(1)

# === Automatically start agents when FastAPI app starts ===

@app.on_event("startup")
def auto_start_agents():
    def _start():
        logger.info("[Auto] Starting all agents on FastAPI startup...")
        start_agents()
        wait_for_agents()
    t = threading.Thread(target=_start)
    t.daemon = True
    t.start()