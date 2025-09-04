# Travel Planning Orchestrator

A FastAPI-based backend that generates personalized travel plans using AI-powered microservices and conversational memory. This project integrates flight, hotel, and guide agents with a large language model (Gemini via LangChain) to deliver robust, user-friendly travel planning via API.

## Features
- **Conversational Travel Planning:** Accepts natural language queries and guides users to provide all required details.
- **AI-Powered Recommendations:** Uses Gemini LLM to recommend flights, hotels, itineraries, and tourism activities.
- **Microservice Architecture:** Integrates separate agents for flights, hotels, and guides.
- **Session-Based Memory:** Remembers user context and previous inputs for seamless multi-step planning.
- **Minimal API Response:** Returns only `message` (full travel plan) and `session_id` for frontend simplicity.

## Endpoints
- `/plan_from_prompt/` — Conversational endpoint for travel planning from user prompts.
- `/complete_travel_plan/` — Generates a full travel plan from structured input.
- `/analyze_flights/` — Flight search and recommendations.
- `/analyze_hotels/` — Hotel search and recommendations.
- `/generate_itinerary/` — Builds a travel itinerary.
- `/tourism_recommendations/` — Suggests places and activities based on interests and budget.

## How It Works
1. **User Input:** Send a prompt or structured data to the API.
2. **Extraction:** The backend uses Gemini LLM to extract travel details and fill missing info.
3. **Agent Calls:** Flight, hotel, and guide agents are queried for options and recommendations.
4. **Response:** The API returns a detailed travel plan in the `message` field and a `session_id`.

## Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your Gemini API key and SerpAPI key in a `.env` file:
   ```env
   GEMINI_API_KEY=your_google_gemini_api_key
   SERPAPI_API_KEY=your_serpapi_key
   ```
4. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --reload
   ```
5. (Optional) Start the microservices for flights, hotels, and guides.

## Example Request
```json
POST /plan_from_prompt/
{
  "query": "I want to visit Paris in November, budget is 300000"
}
```

## Example Response
```json
{
  "message": "Travel plan generated successfully.\n==== FLIGHTS (Outbound) ====...",
  "session_id": "..."
}
```


## COMMANDS AND OUTPUTS

- starting by running the main fastapi endpoint
  
  <img width="994" height="769" alt="image" src="https://github.com/user-attachments/assets/963b81b7-f56e-462b-8224-e4b2d6de5dee" />

- on giving all required queries in the postman we get the desired detailed output
  
  <img width="1738" height="865" alt="image" src="https://github.com/user-attachments/assets/d47d0504-1ba8-4847-9b7b-7951231c9474" />

- final response in terminal after executing the output

  <img width="1245" height="339" alt="image" src="https://github.com/user-attachments/assets/58d982f3-57c7-4804-b2f4-989fff30ce46" />


## Technologies Used
- FastAPI
- LangChain
- Gemini (Google Generative AI)
- Python 3.11+


## Author
Ankit Singh
