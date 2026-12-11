# Diagnostic Assist

Field-service diagnostic support prototype with customer chat intake, targeted follow-up questions, ranked causes, urgency suggestions, and dispatcher handoff.

## Features

- Customer chat in the browser: choose an equipment family, describe the issue, and answer up to three follow-up questions.
- Dispatcher view with customer details, ranked causes, matching cases, recommended van-load parts, and an urgency suggestion.
- JSON API and interactive API documentation.
- Command-line analysis for sample cases.

## Run locally

Requirements: Python 3.9 or later.

From PowerShell in the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open these pages while the server is running:

- Customer chat: <http://127.0.0.1:8000/>
- Dispatcher view: <http://127.0.0.1:8000/dispatcher>
- API documentation: <http://127.0.0.1:8000/docs>

The chat asks questions one at a time. After the final answer, it submits the analyzed case to the dispatcher queue. Refresh the dispatcher view to see new cases.

## API

- `GET /equipment-families` — list equipment families available in the sample data.
- `POST /chat` — start or continue a customer conversation.
- `GET /dispatcher/cases` — list completed dispatcher cases.
- `GET /dispatcher/cases/{conversation_id}` — retrieve one completed case.
- `POST /questions` — generate intake questions for a description.
- `POST /analyze` — analyze a description and optional customer answers directly.
- `GET /health` — health check.
- `GET /api` — list API routes.

Start a conversation by sending the equipment family and the customer's first message:

```json
{
  "equipment_family": "Water Chiller CH",
  "message": "Chiller short cycling; compressor cuts out after 2-3 minutes."
}
```

`POST /chat` responds with a `conversation_id` and the next question. Send each answer in a follow-up request:

```json
{
  "conversation_id": "returned-conversation-id",
  "message": "It restarts by itself after a short pause."
}
```

Repeat until the response status is `sent_to_dispatcher`. The customer response does not include ranked causes; the completed analysis is available through the dispatcher endpoints.

## Command line

Run an analysis:

```powershell
python main.py --family "Air Compressor CX" --type "CX-450" --description "Compressor overheats after 20 minutes."
```

Generate intake questions only:

```powershell
python main.py --family "Air Compressor CX" --description "Compressor overheats." --questions-only
```

## Tests

Run the test suite with:

```powershell
python -m unittest -v
```

## Prototype limitations

- Cases are loaded from `sample_cases.json`. Retrieval uses token similarity and error-code matching; question selection and urgency suggestions use rules.
- Conversation state and the dispatcher queue are held in memory and are cleared when the server restarts.
- The dispatcher view is not authenticated. This prototype is intended for local evaluation, not production use with real customer data.
- The sample data and resulting suggestions are not a substitute for technician judgment.
