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
from airportsdata import load as load_airports
import re

load_dotenv()
SERP_API_KEY = os.getenv("SERP_API_KEY")
if not SERP_API_KEY:
    raise ValueError("SERP_API_KEY is missing in the environment variables.")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Flight Agent API", version="1.0.0")

# Prompt-based request model
class PromptRequest(BaseModel):
    prompt: str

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
    airline_url: str

class FlightResponse(BaseModel):
    flights: List[FlightInfo] = []
    return_flights: List[FlightInfo] = []
    success: bool = True
    message: str = ""

async def run_search(params):
    try:
        return await asyncio.to_thread(lambda: GoogleSearch(params).get_dict())
    except Exception as e:
        logger.exception(f"SerpAPI search error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search API error: {str(e)}")

async def search_flights(flight_request):
    logger.info(f"Searching flights: {flight_request.origin} to {flight_request.destination}")

    # Use pycountry to detect country code from origin or destination
    gl_code = "us"  # Default
    def get_country_code(location_input):
        location_input = location_input.strip()
        try:
            country = pycountry.countries.get(name=location_input)
            if not country:
                country = pycountry.countries.get(alpha_2=location_input.upper())
            if not country:
                country = pycountry.countries.get(common_name=location_input)
            if country:
                return country.alpha_2.lower()
        except Exception:
            pass
        return None

    # Simple city-to-IATA mapping (expand as needed)

    city_to_iata = {
        "delhi": "DEL", "new delhi": "DEL", "delhi, india": "DEL",
    "mumbai": "BOM", "bombay": "BOM", "mumbai, india": "BOM",
    "bangalore": "BLR", "banglore": "BLR", "blr": "BLR",
    "chennai": "MAA", "madras": "MAA",
    "hyderabad": "HYD", "hyd": "HYD",
    "kolkata": "CCU", "calcutta": "CCU",
    "pune": "PNQ", "ahmedabad": "AMD", "jaipur": "JAI",
    "lucknow": "LKO", "goa": "GOI", "kochi": "COK",
    "trivandrum": "TRV", "bhubaneswar": "BBI", "patna": "PAT",
    "nagpur": "NAG", "indore": "IDR", "guwahati": "GAU",
    "srinagar": "SXR", "amritsar": "ATQ", "varanasi": "VNS",
    "surat": "STV", "ranchi": "IXR", "coimbatore": "CJB",
    "visakhapatnam": "VTZ", "mangalore": "IXE", "chandigarh": "IXC",
    "dehradun": "DED", "raipur": "RPR", "jodhpur": "JDH",
    "udaipur": "UDR",
    "vadodara": "BDQ", "ludhiana": "LUH", "agra": "AGR",
    "bhavnagar": "BHU",
    "amravati": "AMV", "nashik": "ISK", "jamshedpur": "JAM",
    "ranchi": "IXR", "silchar": "IXS", "jammu": "IXJ",
    "aurangabad": "IXU", "kota": "KTU", "tirupati": "TIR",
    "vijayawada": "VGA", "guntur": "GNT", "nellore": "NLR",
    "rajahmundry": "RJA", "tiruchirappalli": "TRZ",
    "kanyakumari": "IXK", "kota": "KTU", "bhopal": "BHO",
    "kanpur": "KNU", "kathmandu": "KTM", "kerala": "COK",
    # ========================= EUROPE =========================
    "london": "LON", "london heathrow": "LHR", "heathrow": "LHR",
    "gatwick": "LGW", "manchester": "MAN", "edinburgh": "EDI",
    "paris": "PAR", "charles de gaulle": "CDG", "ory": "ORY",
    "amsterdam": "AMS", "frankfurt": "FRA", "munich": "MUC",
    "berlin": "BER", "rome": "FCO", "milan": "MXP",
    "madrid": "MAD", "barcelona": "BCN", "lisbon": "LIS",
    "zurich": "ZRH", "geneva": "GVA", "vienna": "VIE",
    "brussels": "BRU", "stockholm": "ARN", "copenhagen": "CPH",
    "oslo": "OSL", "helsinki": "HEL", "athens": "ATH",
    "istanbul": "IST", "dublin": "DUB", "prague": "PRG",
    "budapest": "BUD", "warsaw": "WAW", "moscow": "SVO",
    "saint petersburg": "LED",
    "copenhagen": "CPH", "stockholm": "ARN", "oslo": "OSL",
    "helsinki": "HEL", "athens": "ATH", "istanbul": "IST",
    "germany": "LHR", "berlin": "BER",
    "france": "FRA", "paris": "CDG", "lyon": "LYS",
    "spain": "ESP", "madrid": "MAD", "barcelona": "BCN",
    "sweden": "SWE", "stockholm": "ARN",
    "switzerland": "CHE", "zurich": "ZRH",
    "norway": "NOR", "oslo": "OSL",
    "denmark": "DNK", "copenhagen": "CPH",
    "greece": "GRC", "athens": "ATH",
    "turkey": "TUR", "istanbul": "IST",
    "poland": "POL", "warsaw": "WAW",
    "russia": "RUS", "moscow": "SVO",
    "ukraine": "UKR", "kyiv": "KBP", "kiev": "KBP",
    "hungary": "HUN", "budapest": "BUD",
    "czech republic": "CZE", "prague": "PRG",
    "slovakia": "SVK", "bratislava": "BTS",
    "austria": "AUT", "vienna": "VIE",
    "belgium": "BEL", "brussels": "BRU",
    "netherlands": "NLD", "amsterdam": "AMS",
    "portugal": "PRT", "lisbon": "LIS",
    "ireland": "IRL", "dublin": "DUB",
    "brazil": "BRA", "rio de janeiro": "GIG",
    # ========================= USA & CANADA =========================
    "new york": "JFK", "jfk": "JFK", "newark": "EWR", "laguardia": "LGA",
    "los angeles": "LAX", "san francisco": "SFO", "chicago": "ORD",
    "houston": "IAH", "dallas": "DFW", "miami": "MIA",
    "boston": "BOS", "washington": "IAD", "dc": "IAD",
    "atlanta": "ATL", "seattle": "SEA", "las vegas": "LAS",
    "orlando": "MCO", "san diego": "SAN", "philadelphia": "PHL",
    "phoenix": "PHX", "denver": "DEN", "detroit": "DTW",
    "toronto": "YYZ", "montreal": "YUL", "vancouver": "YVR",
    "calgary": "YYC", "ottawa": "YOW", "edmonton": "YEG", "minneapolis": "MSP",
    "minnesota": "MSP", "brooklyn": "JFK",
    # ========================= SOUTH AMERICA =========================
    "sao paulo": "GRU", "rio de janeiro": "GIG",
    "buenos aires": "EZE", "bogota": "BOG", "lima": "LIM",
    "santiago": "SCL", "quito": "UIO", "montevideo": "MVD",
    "caracas": "CCS", "mexico city": "MEX", "guadalajara": "GDL",
    "cancun": "CUN", "merida": "MID",
    # ========================= AFRICA =========================
    "johannesburg": "JNB", "cape town": "CPT", "durban": "DUR",
    "nairobi": "NBO", "lagos": "LOS", "accra": "ACC",
    "addis ababa": "ADD", "cairo": "CAI", "casablanca": "CMN",
    "marrakesh": "RAK", "tunis": "TUN", "algiers": "ALG",
    "dakar": "DKR", "abidjan": "ABJ",
    # ========================= MIDDLE EAST =========================
    "dubai": "DXB", "abu dhabi": "AUH", "doha": "DOH",
    "kuwait": "KWI", "muscat": "MCT", "riyadh": "RUH",
    "jeddah": "JED", "amman": "AMM", "tel aviv": "TLV",
    # ========================= ASIA PACIFIC =========================
    "tokyo": "HND", "narita": "NRT", "osaka": "KIX",
    "seoul": "ICN", "beijing": "PEK", "shanghai": "PVG",
    "hong kong": "HKG", "singapore": "SIN", "bangkok": "BKK",
    "phuket": "HKT", "bali": "DPS", "jakarta": "CGK",
    "kuala lumpur": "KUL", "manila": "MNL", "hanoi": "HAN",
    "ho chi minh": "SGN", "taipei": "TPE","malaysia": "KUL",
    "maldives": "MLE","japan": "NRT","south korea": "ICN", "singapore": "SIN",
    "philippines": "MNL", "thailand": "BKK","vietnam": "SGN","laos": "VTE",
    "brunei": "BWN","myanmar": "RGN", "cambodia": "PNH","taiwan": "TPE",
    "mongolia": "ULN","sri lanka": "CMB","colombo": "CMB","russia": "SVO",
    "moscow": "SVO",
    # ========================= OCEANIA =========================
    "sydney": "SYD", "sydney, australia": "SYD", "melbourne": "MEL", "brisbane": "BNE",
    "perth": "PER", "auckland": "AKL", "wellington": "WLG",
    "australia": "AUS"
    }

    airports = load_airports()
    def get_iata(location_input):
        key = location_input.strip().lower()
        if ',' in key:
            key = key.split(',')[0].strip()
        # 1. Try manual mapping first
        if key in city_to_iata:
            return city_to_iata[key]
        # 2. Try airportsdata dynamic lookup
        for code, info in airports.items():
            if info.get('city', '').lower() == key:
                return code
        for code, info in airports.items():
            if info.get('country', '').lower() == key:
                return code
        for code, info in airports.items():
            if key in info.get('city', '').lower():
                return code
        for code, info in airports.items():
            if key in info.get('country', '').lower():
                return code
        # 3. Fallback: use first 3 uppercase letters
        return location_input.strip()[:3].upper() if len(location_input.strip()) >= 3 else location_input.strip().upper()

    code_origin = get_country_code(flight_request.origin)
    code_dest = get_country_code(flight_request.destination)
    if code_dest:
        gl_code = code_dest
    elif code_origin:
        gl_code = code_origin

    # Get IATA codes for origin and destination
    # Try to get IATA codes, fallback to first 3 uppercase letters if not found
    def fallback_iata(location_input):
        # Remove country if present
        key = location_input.strip().split(',')[0].strip()
        return key[:3].upper() if len(key) >= 3 else key.upper()

    origin_iata = get_iata(flight_request.origin) or fallback_iata(flight_request.origin)
    dest_iata = get_iata(flight_request.destination) or fallback_iata(flight_request.destination)
    # Validate IATA codes (must be 3 uppercase letters)
    def is_valid_iata(code):
        return isinstance(code, str) and len(code) == 3 and code.isupper()
    if not is_valid_iata(origin_iata):
        logger.error(f"Origin '{flight_request.origin}' could not be mapped to a valid IATA code. Forcing 'LHR' if London, else fallback.")
        if 'london' in flight_request.origin.lower():
            origin_iata = 'LHR'
        else:
            origin_iata = fallback_iata(flight_request.origin)
    if not is_valid_iata(dest_iata):
        logger.error(f"Destination '{flight_request.destination}' could not be mapped to a valid IATA code. Forcing 'SYD' if Sydney, else fallback.")
        if 'sydney' in flight_request.destination.lower():
            dest_iata = 'SYD'
        else:
            dest_iata = fallback_iata(flight_request.destination)

    # Outbound flight search
    params_outbound = {
        "api_key": SERP_API_KEY,
        "engine": "google_flights",
        "hl": "en",
        "gl": gl_code,
        "departure_id": origin_iata,
        "arrival_id": dest_iata,
        "outbound_date": flight_request.outbound_date,
        "currency": "INR",
        "type": flight_request.type
    }
    if flight_request.type == 1 and flight_request.return_date:
        params_outbound["return_date"] = flight_request.return_date
    search_results_outbound = await run_search(params_outbound)
    if "error" in search_results_outbound:
        logger.error(f"Flight search error: {search_results_outbound['error']}")
        return {"error": search_results_outbound["error"]}
    best_flights_outbound = search_results_outbound.get("best_flights", [])
    formatted_flights = []
    for flight in best_flights_outbound:
        if not flight.get("flights"):
            continue
        legs = flight["flights"]
        first_leg = legs[0]
        last_leg = legs[-1]
        # Add price context: one-way or round-trip
        price_context = "(One-way flight price)"
        if flight_request.type == 1 and flight_request.return_date:
            price_context = "(Outbound flight price for round-trip)"
        # Construct airline URL (fallback to Google search if airline not known)
        airline_name = first_leg.get("airline", "Unknown Airline")
        airline_url = f"https://www.google.com/search?q={airline_name.replace(' ', '+')}+official+site"
        formatted_flights.append(FlightInfo(
            airline=airline_name,
            price=f"{flight.get('price', 'N/A')} {price_context}",
            duration=f"{flight.get('total_duration', 'N/A')} min",
            stops="Nonstop" if len(legs) == 1 else f"{len(legs) - 1} stop(s)",
            departure=f"{first_leg.get('departure_airport', {}).get('name', 'Unknown')} ({first_leg.get('departure_airport', {}).get('id', '???')}) at {first_leg.get('departure_airport', {}).get('time', 'N/A')}",
            arrival=f"{last_leg.get('arrival_airport', {}).get('name', 'Unknown')} ({last_leg.get('arrival_airport', {}).get('id', '???')}) at {last_leg.get('arrival_airport', {}).get('time', 'N/A')}",
            travel_class=first_leg.get("travel_class", "Economy"),
            return_date=flight_request.return_date,
            airline_logo=first_leg.get("airline_logo", ""),
            airline_url=airline_url
        ))

    formatted_return_flights = []
    if flight_request.type == 1 and flight_request.return_date:
        # Return flight search only for round-trip
        params_return = {
            "api_key": SERP_API_KEY,
            "engine": "google_flights",
            "hl": "en",
            "gl": gl_code,
            "departure_id": dest_iata,
            "arrival_id": origin_iata,
            "outbound_date": flight_request.return_date,
            "currency": "INR",
            "type": flight_request.type
        }
        search_results_return = await run_search(params_return)
        best_flights_return = search_results_return.get("best_flights", [])
        for flight in best_flights_return:
            if not flight.get("flights"):
                continue
            legs = flight["flights"]
            first_leg = legs[0]
            last_leg = legs[-1]
            price_context = "(Return flight price for round-trip)"
            airline_name = first_leg.get("airline", "Unknown Airline")
            airline_url = f"https://www.google.com/search?q={airline_name.replace(' ', '+')}+official+site"
            formatted_return_flights.append(FlightInfo(
                airline=airline_name,
                price=f"{flight.get('price', 'N/A')} {price_context}",
                duration=f"{flight.get('total_duration', 'N/A')} min",
                stops="Nonstop" if len(legs) == 1 else f"{len(legs) - 1} stop(s)",
                departure=f"{first_leg.get('departure_airport', {}).get('name', 'Unknown')} ({first_leg.get('departure_airport', {}).get('id', '???')}) at {first_leg.get('departure_airport', {}).get('time', 'N/A')}",
                arrival=f"{last_leg.get('arrival_airport', {}).get('name', 'Unknown')} ({last_leg.get('arrival_airport', {}).get('id', '???')}) at {last_leg.get('arrival_airport', {}).get('time', 'N/A')}",
                travel_class=first_leg.get("travel_class", "Economy"),
                return_date=flight_request.return_date,
                airline_logo=first_leg.get("airline_logo", ""),
                airline_url=airline_url
            ))

    logger.info(f"Found {len(formatted_flights)} outbound flights and {len(formatted_return_flights)} return flights")
    return {
        "flights": [flight.model_dump() for flight in formatted_flights],
        "return_flights": [flight.model_dump() for flight in formatted_return_flights]
    }

def extract_flight_fields(prompt: str):
    # Simple regex-based extraction for demo
    fields = {
        "origin": None,
        "destination": None,
        "outbound_date": None,
        "return_date": "",
        "type": 1
    }
    patterns = {
        "origin": r"origin\s*[:=\-]?\s*([\w\s]+)",
        "destination": r"destination\s*[:=\-]?\s*([\w\s]+)",
        "outbound_date": r"outbound[_\- ]date\s*[:=\-]?\s*([\w\-]+)",
        "return_date": r"return[_\- ]date\s*[:=\-]?\s*([\w\-]+)",
        "type": r"type\s*[:=\-]?\s*(\d+)"
    }
    for key, pat in patterns.items():
        m = re.search(pat, prompt, re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            if key == "type":
                try:
                    val = int(val)
                except:
                    val = 1
            fields[key] = val
    return fields

@app.post("/search_flights/", response_model=FlightResponse)
async def get_flights(request: PromptRequest):
    fields = extract_flight_fields(request.prompt)
    required = ["origin", "destination", "outbound_date"]
    missing = [k for k in required if not fields[k]]
    if missing:
        return FlightResponse(
            flights=[],
            return_flights=[],
            success=False,
            message=f"Missing required fields: {', '.join(missing)}"
        )
    # Compose a dummy FlightRequest-like object
    class DummyReq:
        def __init__(self, d):
            self.origin = d["origin"]
            self.destination = d["destination"]
            self.outbound_date = d["outbound_date"]
            self.return_date = d["return_date"]
            self.type = d["type"]
    dummy = DummyReq(fields)
    try:
        flights_data = await search_flights(dummy)
        if isinstance(flights_data, dict) and "error" in flights_data:
            raise HTTPException(status_code=400, detail=flights_data["error"])
        flights = flights_data.get("flights", [])
        return_flights = flights_data.get("return_flights", [])
        if not flights and not return_flights:
            return FlightResponse(
                flights=[],
                return_flights=[],
                success=False,
                message="No flights found for the specified criteria."
            )
        if flights and not return_flights:
            return FlightResponse(
                flights=flights,
                return_flights=[],
                success=True,
                message=f"Found {len(flights)} outbound flights. No return flights found."
            )
        return FlightResponse(
            flights=flights,
            return_flights=return_flights,
            success=True,
            message=f"Found {len(flights)} outbound flights and {len(return_flights)} return flights"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Flight search endpoint error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Flight search error: {str(e)}")

@app.get("/health/")
async def health_check():
    return {"status": "healthy", "message": "Flight Agent is running"}

if __name__ == "__main__":
    logger.info("Starting Flight Agent API server")
    uvicorn.run(app, host="0.0.0.0", port=8001)
