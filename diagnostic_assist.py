import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
ERROR_CODE_RE = re.compile(r"\b[A-Z]{1,4}-?\d{2,4}\b", re.UNICODE)
STOP_WORDS = {
    "about", "after", "again", "all", "and", "again", "from", "for", "has",
    "have", "in", "is", "it", "looks", "machine", "of", "on", "the", "this",
    "to", "under", "with", "won", "wont",
}


def tokenize(text: str) -> list[str]:
    words = []
    for word in TOKEN_RE.findall((text or "").lower()):
        if word not in STOP_WORDS and len(word) > 1:
            words.append(word)
    return words


def extract_error_codes(text: str) -> set[str]:
    return {code.upper().replace(" ", "") for code in ERROR_CODE_RE.findall(text or "")}


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    shared = sum(value * b[key] for key, value in a.items() if key in b)
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    return shared / (norm_a * norm_b) if norm_a and norm_b else 0.0


def classify_outcome(case: dict) -> str:
    resolution = (case.get("resolution_text") or "").lower()
    description = (case.get("customer_description") or "").lower()
    technician_notes = (case.get("technician_notes") or "").lower()
    text = " ".join((resolution, technician_notes))

    if "not a technical" in text or "billing" in description or "invoice" in description:
        return "not_technical"
    if "warranty" in text or "under warranty" in text:
        return "warranty_swap"
    if "no fault" in text or "no fault found" in text:
        return "no_fault"
    if "temp fix" in technician_notes or "temporary" in technician_notes or "rebook" in technician_notes:
        return "temporary_fix"
    if resolution or case.get("parts_replaced"):
        return "fixed"
    return "unresolved"


class DiagnosticAssist:
    def __init__(self, cases: Iterable[dict]):
        self.cases = list(cases)
        self.fixed_cases = [
            case for case in self.cases
            if classify_outcome(case) == "fixed"
        ]

        self.family_cases: dict[str, list[dict]] = defaultdict(list)
        self.type_cases: dict[str, list[dict]] = defaultdict(list)
        for case in self.fixed_cases:
            family = case.get("equipment_family")
            equipment_type = case.get("equipment_type")
            if family:
                self.family_cases[family].append(case)
            if equipment_type:
                self.type_cases[equipment_type].append(case)

    @classmethod
    def from_json(cls, path: str | Path) -> "DiagnosticAssist":
        with open(path, "r", encoding="utf-8") as handle:
            cases = json.load(handle)
        return cls(cases)

    def retrieve(
        self,
        description: str,
        equipment_family: str,
        equipment_type: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict]:
        query_tokens = Counter(tokenize(description))
        query_codes = extract_error_codes(description)
        results = []

        for case in self.fixed_cases:
            if case.get("equipment_family") != equipment_family:
                continue

            symptom_text = " ".join((
                case.get("customer_description", ""),
                " ".join(extract_error_codes(case.get("customer_description", ""))),
            ))
            score = cosine(query_tokens, Counter(tokenize(symptom_text)))

            case_codes = extract_error_codes(case.get("customer_description", ""))
            score += 0.35 * len(query_codes & case_codes)
            if equipment_type and case.get("equipment_type") == equipment_type:
                score *= 1.25
            if score > 0:
                results.append({"case": case, "score": score})

        results.sort(
            key=lambda item: (
                item["score"],
                item["case"].get("created_at", ""),
                item["case"].get("case_id", ""),
            ),
            reverse=True,
        )
        return results[:limit]

    def rank_causes(
        self,
        description: str,
        equipment_family: str,
        equipment_type: Optional[str] = None,
    ) -> tuple[list[dict], list[dict]]:
        neighbors = self.retrieve(
            description,
            equipment_family,
            equipment_type,
            limit=10,
        )
        weighted_causes: dict[str, float] = defaultdict(float)

        for neighbor in neighbors:
            case = neighbor["case"]
            cause = (case.get("resolution_text") or "").strip()
            if not cause:
                continue
            weighted_causes[cause] += neighbor["score"]

        total = sum(weighted_causes.values())
        if total > 0:
            causes = [
                {
                    "cause": cause,
                    "probability": weight / total,
                    "case_count": sum(
                        1 for neighbor in neighbors
                        if (neighbor["case"].get("resolution_text") or "").strip() == cause
                    ),
                }
                for cause, weight in weighted_causes.items()
            ]
        else:
            causes = []

        causes.sort(
            key=lambda item: (-item["probability"], -item["case_count"], item["cause"]),
        )

        unknown_mass = 0.15 if neighbors and causes else 1.0
        remaining = 1.0 - unknown_mass
        if causes:
            for item in causes:
                item["probability"] *= remaining

        causes.append({
            "cause": "other / unknown",
            "probability": unknown_mass,
            "case_count": 0,
        })

        return causes, neighbors

    def recommend_parts(self, neighbors: list[dict], limit: int = 5) -> list[str]:
        counts: dict[str, float] = defaultdict(float)
        for neighbor in neighbors:
            case = neighbor["case"]
            weight = neighbor["score"]
            for part in case.get("parts_replaced") or []:
                counts[part] += weight
        ranked = sorted(counts, key=lambda part: (-counts[part], part))
        return ranked[:limit]

    def suggest_urgency(self, description: str) -> dict:
        text = description.lower()
        urgent_terms = (
            "leak", "spray", "spraying", "puddle", "smoke", "burning",
            "pressure", "safety", "sparks", "hot", "overheat",
        )
        urgent_count = sum(term in text for term in urgent_terms)
        if urgent_count >= 2:
            level = "urgent"
            reason = "Multiple safety or loss-of-service cues detected"
        elif urgent_count == 1:
            level = "soon"
            reason = "Potential service or safety cue detected"
        else:
            level = "routine"
            reason = "No strong urgency cues detected"
        return {"level": level, "reason": reason}

    def classify_flags(self, description: str) -> dict[str, bool]:
        text = description.lower()
        return {
            "non_technical": any(
                term in text
                for term in ("invoice", "billing", "account manager", "callback")
            ),
            "likely_warranty": any(
                term in text
                for term in ("warranty", "third time", "repeated")
            ),
            "likely_no_fault": any(
                term in text
                for term in ("no fault", "first attempt", "most mornings")
            ),
        }

    def select_questions(
        self,
        description: str,
        limit: int = 3,
    ) -> list[str]:
        text = description.lower()
        error_codes = extract_error_codes(description)
        has_duration = bool(re.search(
            r"\b\d+(?:-\d+)?\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b",
            text,
        ))
        load_context = any(
            phrase in text for phrase in ("under load", "high load", "while loaded")
        )
        short_cycle = any(
            phrase in text
            for phrase in (
                "short cycl", "cuts out", "cut out", "shuts off", "shuts down",
                "turns off", "stops after", "stops running", "cycles off",
            )
        )
        questions = []

        panel_details_known = any(
            phrase in text
            for phrase in ("light", "display", "screen", "error", "code", "blank")
        ) or bool(error_codes)
        if (
            any(term in text for term in ("start", "power", "dead"))
            and not panel_details_known
        ):
            questions.append("Is the control panel lit, and does it show an error code?")
        if (
            any(term in text for term in ("noise", "rattl", "knock"))
            and not load_context
        ):
            questions.append("Does the noise happen only when the machine is under load?")
        if "leak" in text or "drip" in text or "puddle" in text or "oil" in text:
            has_rate = bool(re.search(
                r"\b(?:\d+\s*)?(?:drops?|drips?)\b|"
                r"\b(?:slow|slowly|steady|steadily|continuous|continuously)\b",
                text,
            ))
            has_location = any(
                phrase in text for phrase in ("from", "near", "under", "around", "at the")
            )
            if not has_rate and not has_location:
                questions.append("Where is the fluid coming from, and is it a drip or a steady flow?")
            elif not has_rate:
                questions.append("Is the leak a slow drip or a steady flow?")
            elif not has_location:
                questions.append("Where does the fluid appear to be coming from?")
        if any(term in text for term in ("overheat", "hot", "temperature")):
            if not has_duration:
                questions.append("How long does the machine run before overheating?")
            elif not load_context:
                questions.append("Does it overheat only under load, or also while idle?")

        if short_cycle:
            questions.append(
                "Does the compressor restart by itself after it cuts out, "
                "or does it need a reset?"
            )
        if error_codes and short_cycle:
            questions.append(
                "Does the error code appear before the compressor cuts out, "
                "or only after it stops?"
            )
        elif error_codes and not any(
            phrase in text for phrase in ("error code", "code appears", "code shows")
        ):
            questions.append("When does the displayed code appear: at startup or after the symptom begins?")
        elif "error" in text and not error_codes:
            questions.append("What exact error code is currently displayed?")

        onset_known = any(
            phrase in text
            for phrase in (
                "since", "first noticed", "started yesterday", "started today",
                "began yesterday", "began today", "last week", "last month",
                "for a week", "for a month",
            )
        )
        if len(questions) < limit and not onset_known:
            questions.append("When did you first notice this problem?")

        return questions[:limit]

    def analyze(
        self,
        description: str,
        equipment_family: str,
        equipment_type: Optional[str] = None,
        answers: Optional[Iterable[str]] = None,
    ) -> dict:
        customer_answers = [
            answer.strip()
            for answer in (answers or [])
            if answer and answer.strip()
        ]
        if len(customer_answers) > 3:
            raise ValueError("at most 3 customer answers are supported")
        analysis_text = " ".join([description, *customer_answers])
        causes, neighbors = self.rank_causes(
            analysis_text,
            equipment_family,
            equipment_type,
        )
        return {
            "equipment_family": equipment_family,
            "equipment_type": equipment_type,
            "description": description,
            "customer_answers": customer_answers,
            "ranked_causes": causes,
            "matching_cases": [
                {
                    "case_id": item["case"].get("case_id"),
                    "equipment_type": item["case"].get("equipment_type"),
                    "customer_description": item["case"].get("customer_description"),
                    "resolution_text": item["case"].get("resolution_text"),
                    "score": round(item["score"], 6),
                }
                for item in neighbors
            ],
            "van_load": self.recommend_parts(neighbors),
            "urgency": self.suggest_urgency(analysis_text),
            "flags": self.classify_flags(analysis_text),
        }

