import os
import uvicorn
import asyncio
import logging
import pycountry
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from serpapi import GoogleSearch
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import re

load_dotenv()
SERP_API_KEY = os.getenv("SERP_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not SERP_API_KEY:
    raise ValueError("SERP_API_KEY is missing in the environment variables.")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing in the environment variables.")
llm = ChatGoogleGenerativeAI(provider="google", model="gemini-2.0-flash", api_key=GEMINI_API_KEY)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Hotel Agent API", version="1.0.0")


# Prompt-based request model
class PromptRequest(BaseModel):
    prompt: str

class HotelInfo(BaseModel):
    name: str
    price: str
    rating: float
    location: str
    link: str
    hotel_url: str

class HotelResponse(BaseModel):
    hotels: List[HotelInfo] = []
    success: bool = True
    message: str = ""

async def run_search(params):
    try:
        return await asyncio.to_thread(lambda: GoogleSearch(params).get_dict())
    except Exception as e:
        logger.exception(f"SerpAPI search error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search API error: {str(e)}")

async def search_hotels(hotel_request):
    logger.info(f"Searching hotels for: {hotel_request.location}")

    # Use pycountry to detect country code from location
    gl_code = "us"  # Default
    location_input = hotel_request.location.strip()
    try:
        # Try to get country by name
        country = pycountry.countries.get(name=location_input)
        if not country:
            # Try by alpha_2 code
            country = pycountry.countries.get(alpha_2=location_input.upper())
        if not country:
            # Try by common name
            country = pycountry.countries.get(common_name=location_input)
        if country:
            gl_code = country.alpha_2.lower()
    except Exception:
        pass

    params = {
        "api_key": SERP_API_KEY,
        "engine": "google_hotels",
        "q": hotel_request.location,
        "hl": "en",
        "gl": gl_code,
        "check_in_date": hotel_request.check_in_date,
        "check_out_date": hotel_request.check_out_date,
        "currency": hotel_request.currency,
        "sort_by": 3,
        "rating": 8
    }

    search_results = await run_search(params)

    if "error" in search_results:
        logger.error(f"Hotel search error: {search_results['error']}")
        return {"error": search_results["error"]}

    hotel_properties = search_results.get("properties", [])
    # If no hotels found, retry with just city name and minimal filters
    if not hotel_properties and len(hotel_request.location) > 0:
        logger.info("No hotels found, retrying with city name only and minimal filters...")
        retry_params = {
            "api_key": SERP_API_KEY,
            "engine": "google_hotels",
            "q": hotel_request.location.split(",")[0],
            "hl": "en",
            "gl": gl_code,
        }
        retry_results = await run_search(retry_params)
        hotel_properties = retry_results.get("properties", [])

    formatted_hotels = []
    if not hotel_properties:
        logger.warning("No hotels found in search results")
        # Return a valid response with empty hotels list and success False
        return {
            "hotels": [],
            "summary": "No hotels found for the specified criteria.",
            "success": False
        }

    for hotel in hotel_properties:
        try:
            # Add price context: per night or total stay
            nights = 1
            try:
                from datetime import datetime as dt
                check_in = dt.strptime(hotel_request.check_in_date, "%Y-%m-%d")
                check_out = dt.strptime(hotel_request.check_out_date, "%Y-%m-%d")
                nights = (check_out - check_in).days
                if nights < 1:
                    nights = 1
            except Exception:
                nights = 1
            price_per_night = hotel.get("rate_per_night", {}).get("lowest", "N/A")
            # Remove currency symbols and commas for float conversion
            def parse_price(price_str):
                import re
                if not isinstance(price_str, str):
                    return None
                cleaned = re.sub(r'[^0-9.]', '', price_str)
                try:
                    return float(cleaned)
                except Exception:
                    return None
            price_float = parse_price(price_per_night)
            if price_float is not None:
                total_price_val = price_float * nights
                total_price = f"\u20b9{int(total_price_val):,}" if price_per_night.startswith('\u20b9') else f"{total_price_val}"
                price_context = f"{price_per_night} per night ({total_price} for entire stay)"
            else:
                price_context = f"{price_per_night} per night (N/A for entire stay)"
            hotel_name = hotel.get("name", "Unknown Hotel")
            hotel_link = hotel.get("link", "N/A")
            # Prefer the provided link, otherwise Google search
            if hotel_link and hotel_link != "N/A":
                hotel_url = hotel_link
            else:
                hotel_url = f"https://www.google.com/search?q={hotel_name.replace(' ', '+')}+hotel+official+site"
            formatted_hotels.append(HotelInfo(
                name=hotel_name,
                price=price_context,
                rating=hotel.get("overall_rating", 0.0),
                location=hotel.get("location", "N/A"),
                link=hotel_link,
                hotel_url=hotel_url
            ))
        except Exception as e:
            logger.warning(f"Error formatting hotel data: {str(e)}")
            continue

    logger.info(f"Found {len(formatted_hotels)} hotels")

    # Format hotels as a string for LLM
    hotels_str = "\n".join([
        f"🏨 {h.name}\n   - Price: {h.price} {hotel_request.currency}\n   - Rating: {h.rating}\n   - Location: {h.location}\n   - [View Hotel]({h.link})"
        for h in formatted_hotels
    ])

    # Use Gemini LLM to make the response attractive
    prompt = f"""
You are an expert travel assistant. Make the following hotel options sound attractive and user-friendly for a traveler. Highlight the best features and make the list engaging:
{hotels_str}
"""
    llm_response = llm.invoke(prompt)
    summary = llm_response.content if hasattr(llm_response, "content") else str(llm_response)

    return {"hotels": [h.dict() for h in formatted_hotels], "summary": summary}

@app.get("/")
async def root():
    return {
        "name": "Hotel Agent API",
        "version": "1.0.0",
        "endpoints": [
            {"path": "/search_hotels/", "method": "POST", "description": "Search for hotels"},
            {"path": "/health/", "method": "GET", "description": "Health check"}
        ]
    }
    
def extract_hotel_fields(prompt: str):
    fields = {
        "location": None,
        "check_in_date": None,
        "check_out_date": None,
        "currency": "INR"
    }
    patterns = {
        "location": r"location\s*[:=\-]?\s*([\w\s]+)",
        "check_in_date": r"check[_\- ]in[_\- ]date\s*[:=\-]?\s*([\w\-]+)",
        "check_out_date": r"check[_\- ]out[_\- ]date\s*[:=\-]?\s*([\w\-]+)",
        "currency": r"currency\s*[:=\-]?\s*([\w]+)"
    }
    for key, pat in patterns.items():
        m = re.search(pat, prompt, re.IGNORECASE)
        if m:
            fields[key] = m.group(1).strip()
    return fields

@app.post("/search_hotels/")
async def get_hotels(request: PromptRequest):
    fields = extract_hotel_fields(request.prompt)
    required = ["location", "check_in_date", "check_out_date"]
    missing = [k for k in required if not fields[k]]
    if missing:
        return {
            "hotels": [],
            "summary": f"Missing required fields: {', '.join(missing)}",
            "success": False
        }
    # Compose a dummy HotelRequest-like object
    class DummyReq:
        def __init__(self, d):
            self.location = d["location"]
            self.check_in_date = d["check_in_date"]
            self.check_out_date = d["check_out_date"]
            self.currency = d["currency"]
    dummy = DummyReq(fields)
    try:
        result = await search_hotels(dummy)
        if isinstance(result, dict) and "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])
        hotels = result.get("hotels", [])
        summary = result.get("summary", "")
        if not hotels:
            return {
                "hotels": [],
                "summary": "No hotels found for the specified criteria.",
                "success": False
            }
        return {
            "hotels": hotels,
            "summary": summary,
            "success": True
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Hotel search endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Hotel search error: {str(e)}")

@app.get("/health/")
async def health_check():
    return {"status": "healthy", "message": "Hotel Agent is running"}

if __name__ == "__main__":
    logger.info("Starting Hotel Agent API server")
    uvicorn.run(app, host="0.0.0.0", port=8002)
