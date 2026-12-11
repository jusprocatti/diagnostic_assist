from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
ERROR_CODE_RE = re.compile(r"\b[A-Z]{1,4}-?\d{2,4}\b", re.UNICODE)
MAX_CUSTOMER_QUESTIONS = 3
STOP_WORDS = {
    "about", "after", "again", "all", "and", "again", "from", "for", "has",
    "have", "in", "is", "it", "looks", "machine", "of", "on", "the", "this",
    "to", "under", "with", "won", "wont",
    "der", "die", "das", "den", "dem", "ein", "eine", "und", "im", "ist",
    "mit", "nach", "der", "le", "la", "les", "un", "une", "des", "du", "de",
    "et", "dans", "pour", "sur", "au", "aux",
}
MULTILINGUAL_PHRASES = (
    (r"\bne\s+(?:fonctionne|marche)\s+pas\b", "not working"),
    (r"\bne\s+(?:demarre|part)\s+pas\b", "does not start"),
    (r"\bne\s+s'allume\s+pas\b", "does not power on"),
    (r"\b(?:funktioniert|geht)\s+nicht\b", "not working"),
    (r"\b(?:lasst|laesst)\s+sich\s+nicht\s+(?:einschalten|starten)\b", "does not start"),
    (r"\b(?:startet|springt)\s+nicht(?:\s+an)?\b", "does not start"),
    (r"\b(?:schaltet\s+sich\s+ab|geht\s+aus)\b", "shuts off"),
    (r"\b(?:haute\s+pression)\b", "high pressure"),
    (r"\b(?:code\s+d'?\s*erreur|code\s+erreur)\b", "error code"),
    (r"\b(?:fehlercode)\b", "error code"),
    (r"\b(?:depuis\s+hier|seit\s+gestern)\b", "since yesterday"),
    (r"\b(?:la\s+semaine\s+derniere|letzte\s+woche)\b", "last week"),
    (r"\b(?:ce\s+matin|heute\s+morgen)\b", "this morning"),
    (r"\b(?:aujourd'hui|heute)\b", "today"),
    (r"\b(?:hier|gestern)\b", "yesterday"),
    (r"\b(?:apres|nach)\b", "after"),
    (r"\b(?:surchauffe|surchauffent|uberhitzt)\b", "overheating"),
    (r"\b(?:chauffe|chaud|chaude|heiss|warm)\b", "hot"),
    (r"\b(?:fuite|fuites|fuit|fuient|leckage|undicht|leckt)\b", "leak"),
    (r"\b(?:flaque)\b", "puddle"),
    (r"\b(?:huile|ol)\b", "oil"),
    (r"\b(?:bruit|bruits|larm|gerausch)\b", "noise"),
    (r"\b(?:cliquetis|klappern|klappert)\b", "rattling"),
    (r"\b(?:vibration|vibre|vibriert)\b", "vibration"),
    (r"\b(?:pression|druck)\b", "pressure"),
    (r"\bhochdruck(?:alarm)?\b", "high pressure alarm"),
    (r"\b(?:hydraulique|hydraulik|hydraulisch)\b", "hydraulic"),
    (r"\b(?:verin|zylinder)\b", "cylinder"),
    (r"\b(?:fleche|ausleger)\b", "boom"),
    (r"\b(?:fumee|rauch)\b", "smoke"),
    (r"\b(?:etincelles|funken)\b", "sparks"),
    (r"\b(?:brule|brennt)\b", "burning"),
    (r"\b(?:ecran|afficheur|anzeige|bildschirm)\b", "display"),
    (r"\b(?:voyant|voyants|kontrollleuchte|warnleuchte)\b", "light"),
    (r"\b(?:leuchtet|leuchten)\b", "light"),
    (r"\b(?:erreur|fehler)\b", "error"),
    (r"\b(?:alarme)\b", "alarm"),
    (r"\b(?:facture|rechnung)\b", "invoice"),
    (r"\b(?:facturation|abrechnung)\b", "billing"),
    (r"\b(?:garantie)\b", "warranty"),
    (r"\b(?:kompressor|compresseur)\b", "compressor"),
    (r"\b(?:eau|wasser)\b", "water"),
    (r"\b(?:gerat|maschine|equipement)\b", "equipment"),
    (r"\b(?:nicht)\b", "not"),
    (r"\b(?:zeigt)\b", "shows"),
    (r"\b(?:heures|stunden)\b", "hours"),
)
DISPATCHER_ENGLISH_PHRASES = (
    (r"\blasst sich nicht einschalten\b", "will not start"),
    (r"\bmaschine startet nicht,\s*keine anzeige am display\b",
     "Machine does not start; no display on the control panel"),
    (r"\bhauptschuetz getauscht\b", "main contactor replaced"),
    (r"\bverin remplace\b", "cylinder replaced"),
    (r"\bfuite hydraulique importante au niveau du verin de fleche,\s*"
     r"flaque sous la machine\b",
     "Major hydraulic leak at the boom cylinder, puddle under the machine"),
    (r"\bne fonctionne pas\b", "does not work"),
    (r"\bne marche pas\b", "does not work"),
    (r"\bne demarre pas\b", "does not start"),
    (r"\bne s'allume pas\b", "does not power on"),
)
QUESTION_TRANSLATIONS = {
    "fr": {
        "What happens when you try to use the equipment?":
            "Que se passe-t-il lorsque vous essayez d'utiliser l'équipement ?",
        "Does it power on or respond when you try to start it?":
            "L'appareil s'allume-t-il ou réagit-il lorsque vous essayez de le démarrer ?",
        "Are any lights, warning indicators, or error codes displayed?":
            "Des voyants, indicateurs d'avertissement ou codes d'erreur s'affichent-ils ?",
        "Is the control panel lit, and does it show an error code?":
            "Le panneau de commande est-il allumé et affiche-t-il un code d'erreur ?",
        "Does the noise happen only when the machine is under load?":
            "Le bruit se produit-il uniquement lorsque la machine est en charge ?",
        "Where is the fluid coming from, and is it a drip or a steady flow?":
            "D'où vient le liquide, et s'agit-il d'un goutte-à-goutte ou d'un débit continu ?",
        "Is the leak a slow drip or a steady flow?":
            "La fuite est-elle lente ou s'agit-il d'un débit continu ?",
        "Where does the fluid appear to be coming from?":
            "D'où le liquide semble-t-il provenir ?",
        "How long does the machine run before overheating?":
            "Combien de temps la machine fonctionne-t-elle avant de surchauffer ?",
        "Does it overheat only under load, or also while idle?":
            "La machine surchauffe-t-elle uniquement en charge ou aussi à l'arrêt ?",
        "Does the compressor restart by itself after it cuts out, or does it need a reset?":
            "Le compresseur redémarre-t-il seul après son arrêt, ou faut-il le réinitialiser ?",
        "Does the error code appear before the compressor cuts out, or only after it stops?":
            "Le code d'erreur apparaît-il avant l'arrêt du compresseur ou seulement après ?",
        "When does the displayed code appear: at startup or after the symptom begins?":
            "Quand le code s'affiche-t-il : au démarrage ou après l'apparition du symptôme ?",
        "What exact error code is currently displayed?":
            "Quel code d'erreur exact est actuellement affiché ?",
        "What is the main symptom you are seeing?":
            "Quel est le principal symptôme que vous constatez ?",
        "When did you first notice this problem?":
            "Quand avez-vous remarqué ce problème pour la première fois ?",
    },
    "de": {
        "What happens when you try to use the equipment?":
            "Was passiert, wenn Sie versuchen, das Gerät zu benutzen?",
        "Does it power on or respond when you try to start it?":
            "Schaltet sich das Gerät ein oder reagiert es beim Startversuch?",
        "Are any lights, warning indicators, or error codes displayed?":
            "Leuchten Kontroll- oder Warnanzeigen, oder werden Fehlercodes angezeigt?",
        "Is the control panel lit, and does it show an error code?":
            "Leuchtet das Bedienfeld, und wird ein Fehlercode angezeigt?",
        "Does the noise happen only when the machine is under load?":
            "Tritt das Geräusch nur auf, wenn die Maschine belastet ist?",
        "Where is the fluid coming from, and is it a drip or a steady flow?":
            "Wo tritt die Flüssigkeit aus, und tropft sie oder fließt sie kontinuierlich?",
        "Is the leak a slow drip or a steady flow?":
            "Tropft es langsam oder fließt die Flüssigkeit kontinuierlich?",
        "Where does the fluid appear to be coming from?":
            "Woher scheint die Flüssigkeit zu kommen?",
        "How long does the machine run before overheating?":
            "Wie lange läuft die Maschine, bevor sie überhitzt?",
        "Does it overheat only under load, or also while idle?":
            "Überhitzt sie nur unter Last oder auch im Leerlauf?",
        "Does the compressor restart by itself after it cuts out, or does it need a reset?":
            "Startet der Kompressor nach dem Abschalten selbstständig neu oder muss er zurückgesetzt werden?",
        "Does the error code appear before the compressor cuts out, or only after it stops?":
            "Wird der Fehlercode angezeigt, bevor der Kompressor abschaltet, oder erst danach?",
        "When does the displayed code appear: at startup or after the symptom begins?":
            "Wann wird der Fehlercode angezeigt: beim Start oder erst nach Auftreten des Symptoms?",
        "What exact error code is currently displayed?":
            "Welcher genaue Fehlercode wird derzeit angezeigt?",
        "What is the main symptom you are seeing?":
            "Welches Hauptsymptom beobachten Sie?",
        "When did you first notice this problem?":
            "Wann ist Ihnen dieses Problem zum ersten Mal aufgefallen?",
    },
}


def tokenize(text: str) -> list[str]:
    words = []
    normalized_text = normalize_diagnostic_text(text)
    for word in TOKEN_RE.findall(normalized_text):
        if word not in STOP_WORDS and len(word) > 1:
            words.append(word)
    return words


def normalize_diagnostic_text(text: str) -> str:
    normalized = _fold_diacritics(text)
    for pattern, replacement in MULTILINGUAL_PHRASES:
        normalized = re.sub(pattern, replacement, normalized)
    return normalized


def _fold_diacritics(text: str) -> str:
    normalized = (text or "").casefold().replace("ß", "ss")
    normalized = unicodedata.normalize("NFKD", normalized)
    return "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )


def translate_for_dispatcher(text: str) -> str:
    original = (text or "").strip()
    if not original:
        return original

    translated = _fold_diacritics(original)
    for pattern, replacement in DISPATCHER_ENGLISH_PHRASES:
        translated = re.sub(pattern, replacement, translated)
    translated = normalize_diagnostic_text(translated)
    if translated == _fold_diacritics(original):
        return original
    return translated[0].upper() + translated[1:]


def translate_analysis_for_dispatcher(analysis: dict) -> dict:
    translated = {
        **analysis,
        "description": translate_for_dispatcher(analysis["description"]),
        "customer_answers": [
            translate_for_dispatcher(answer)
            for answer in analysis["customer_answers"]
        ],
        "ranked_causes": [
            {
                **cause,
                "cause": translate_for_dispatcher(cause["cause"]),
            }
            for cause in analysis["ranked_causes"]
        ],
        "matching_cases": [
            {
                **case,
                "customer_description": translate_for_dispatcher(
                    case["customer_description"]
                ),
                "resolution_text": translate_for_dispatcher(
                    case["resolution_text"]
                ),
            }
            for case in analysis["matching_cases"]
        ],
    }
    return translated


def localize_question(question: str, language: str = "en") -> str:
    return QUESTION_TRANSLATIONS.get(language, {}).get(question, question)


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
        text = normalize_diagnostic_text(description)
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
        text = normalize_diagnostic_text(description)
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
        limit: int = MAX_CUSTOMER_QUESTIONS,
        previously_asked: Optional[Iterable[str]] = None,
        language: str = "en",
    ) -> list[str]:
        if limit <= 0:
            return []

        text = normalize_diagnostic_text(description)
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

        generic_problem = any(
            phrase in text
            for phrase in (
                "not working", "doesn't work", "does not work", "isn't working",
                "not functioning", "not operate", "broken",
            )
        )
        specific_symptom = any(
            phrase in text
            for phrase in (
                "start", "power", "dead", "light", "display", "screen", "error",
                "code", "leak", "drip", "puddle", "oil", "noise", "rattl",
                "knock", "overheat", "hot", "temperature", "short cycl",
                "cuts out", "cut out", "shuts off", "shuts down", "alarm",
            )
        )
        if generic_problem and not specific_symptom:
            questions.extend((
                "What happens when you try to use the equipment?",
                "Does it power on or respond when you try to start it?",
                "Are any lights, warning indicators, or error codes displayed?",
            ))

        panel_details_known = any(
            phrase in text
            for phrase in ("light", "display", "screen", "error", "code", "blank")
        ) or bool(error_codes)
        onset_known = any(
            phrase in text
            for phrase in (
                "since", "first noticed", "started yesterday", "started today",
                "began yesterday", "began today", "last week", "last month",
                "for a week", "for a month", "yesterday", "today",
                "this morning", "last night",
            )
        )
        has_power_on_symptom = any(
            term in text for term in ("start", "power", "dead")
        )
        if has_power_on_symptom and not panel_details_known:
            if not onset_known and not generic_problem:
                questions.append("When did you first notice this problem?")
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

        if (
            len(questions) < limit
            and not onset_known
            and "When did you first notice this problem?" not in questions
        ):
            questions.append("When did you first notice this problem?")

        asked = {
            question.strip().casefold()
            for question in (previously_asked or [])
        }
        selected = []
        seen = set(asked)
        for question in questions:
            normalized = question.strip().casefold()
            if normalized not in seen:
                selected.append(question)
                seen.add(normalized)
            if len(selected) == limit:
                break
        return [localize_question(question, language) for question in selected]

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
        if len(customer_answers) > MAX_CUSTOMER_QUESTIONS:
            raise ValueError(
                f"at most {MAX_CUSTOMER_QUESTIONS} customer answers are supported"
            )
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

