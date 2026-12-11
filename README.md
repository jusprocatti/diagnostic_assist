# Diagnostic Assist

Field-service diagnostic support prototype with customer chat intake, targeted follow-up questions, ranked causes, urgency suggestions, and dispatcher handoff.

## Features

- Customer chat in the browser: choose an equipment family, describe the issue, and answer up to three follow-up questions.
- Customer chat interface and follow-up questions are available in English, French, and German. Common French and German equipment symptoms are normalized for rule-based matching, while the original customer wording is retained for the dispatcher.
- Dispatcher view with customer details in English, ranked causes, similar-case IDs and summaries, recommended van-load parts, and an urgency suggestion.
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

The chat asks questions one at a time. After the final answer, the customer immediately sees a submission confirmation while analysis runs in the background. The dispatcher view refreshes automatically and shows the case as processing until the analysis is ready.

## Gemini enrichment

The rule-based analysis always runs. To add a Gemini-generated dispatcher brief with supporting evidence, safe follow-up checks, and uncertainties:

```powershell
Copy-Item .env.example .env
notepad .env
python -m uvicorn app:app --reload
```

Set `GEMINI_API_KEY` in `.env` using a key created in [Google AI Studio](https://aistudio.google.com/apikey). `GEMINI_MODEL` is optional and defaults to `gemini-4-hydrogen`, which currently offers free-tier input/output tokens; overriding the model may change eligibility or pricing. The app also accepts these values from the process environment. Keep real keys in `.env`; it is excluded from Git. Without a key or explicit customer-data approval, cases still receive the existing rule-based analysis and the dispatcher view indicates Gemini is disabled. Transient Gemini errors (including HTTP 503) are retried up to three times. If enrichment still fails, the customer chat completes with the rule-based analysis and the dispatcher view marks Gemini as unavailable.

Gemini enrichment is disabled until `GEMINI_ALLOW_CUSTOMER_DATA=true` is explicitly set. When enabled, the case description, customer answers, retrieved matching-case symptoms and resolutions, and the rule-based analysis are sent to Google's Gemini API. The request disables stored interaction state (`store=False`), but customer data is still transmitted to Google for processing. Google's [free tier terms](https://ai.google.dev/gemini-api/docs/pricing) state that submitted content may be used to improve its products. Review those terms and your organization's privacy requirements before opting in. The free tier has usage limits; check your active limits in [Google AI Studio](https://aistudio.google.com/rate-limit).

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

Repeat until the response status is `processing`. The customer response does not include ranked causes; the completed analysis appears automatically in the dispatcher view and is available through the dispatcher endpoints.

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

- Cases are loaded from `sample_cases.json`. Retrieval uses token similarity and error-code matching; question selection and urgency suggestions use rules. Gemini adds dispatcher context but does not replace the ranked causes or probabilities.
- French and German diagnostic normalization covers common equipment symptoms and safety cues; uncommon phrasing may not match the English-based case corpus as well.
- Dispatcher text uses local phrase translations for supported French and German symptom descriptions and sample-case resolutions; unrecognized wording may need a human translation.
- Conversation state and the dispatcher queue are held in memory and are cleared when the server restarts.
- The dispatcher view is not authenticated. This prototype is intended for local evaluation, not production use with real customer data.
- Gemini output can be inaccurate and must be reviewed by a dispatcher; it is not a substitute for technician judgment.
- The sample data and resulting suggestions are not a substitute for technician judgment.
