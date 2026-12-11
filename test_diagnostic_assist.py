from pathlib import Path
import unittest
from unittest.mock import patch

import httpx
from fastapi import BackgroundTasks
from google.genai.interactions import Interaction
from google.genai._gaos.lib.compat_errors import InternalServerError

from app import (
    CustomerChatRequest,
    api_index,
    analyze_for_dispatcher,
    chat,
    gemini_disabled_status,
    get_dispatcher_case,
    process_conversation,
    root,
)
from diagnostic_assist import DiagnosticAssist
from gemini_enrichment import (
    DispatcherInsights,
    GeminiEnricher,
    GeminiEnrichmentError,
)


class DiagnosticAssistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assist = DiagnosticAssist.from_json("sample_cases.json")

    def test_retrieval_uses_customer_symptoms(self):
        _, neighbors = self.assist.rank_causes(
            "display dead and unit will not start",
            "Air Compressor CX",
            "CX-450",
        )
        self.assertGreater(len(neighbors), 0)

    def test_error_code_retrieval_prefers_matching_case(self):
        neighbors = self.assist.retrieve(
            "compressor overheats and shows E-207",
            "Air Compressor CX",
            "CX-450",
        )
        self.assertGreater(len(neighbors), 0)
        self.assertEqual(neighbors[0]["case"]["case_id"], "C-48899")

    def test_french_and_german_input_matches_english_and_french_cases(self):
        examples = (
            (
                "Le compresseur surchauffe après 20 minutes et affiche l'alarme haute pression.",
                "Air Compressor CX",
                "C-48899",
            ),
            (
                "Der Kompressor überhitzt nach 20 Minuten und der Hochdruckalarm leuchtet.",
                "Air Compressor CX",
                "C-48899",
            ),
            (
                "Fuite hydraulique importante au niveau du vérin de flèche, flaque sous la machine.",
                "Aerial Platform AP",
                "C-48755",
            ),
        )

        for description, family, expected_case_id in examples:
            with self.subTest(description=description):
                matches = self.assist.retrieve(description, family)
                self.assertTrue(matches)
                self.assertEqual(matches[0]["case"]["case_id"], expected_case_id)

    def test_german_cannot_switch_on_phrase_matches_start_failure_case(self):
        matches = self.assist.retrieve(
            "lässt sich nicht einschalten",
            "Air Compressor CX",
            "CX-450",
        )

        self.assertTrue(matches)
        self.assertEqual(matches[0]["case"]["case_id"], "C-48377")

    def test_dispatcher_analysis_is_in_english_and_shows_similar_case_ids(self):
        with patch("app.gemini_enricher", None):
            result = analyze_for_dispatcher(
                "lässt sich nicht einschalten",
                "Air Compressor CX",
                answers=["gestern"],
            )

        self.assertEqual(result["description"], "Will not start")
        self.assertEqual(result["customer_answers"], ["Yesterday"])
        self.assertTrue(any(
            cause["cause"] == "Main contactor replaced."
            for cause in result["ranked_causes"]
        ))
        similar_case = next(
            case for case in result["matching_cases"]
            if case["case_id"] == "C-48377"
        )
        self.assertEqual(
            similar_case["customer_description"],
            "Machine does not start; no display on the control panel.",
        )
        self.assertEqual(
            similar_case["resolution_text"],
            "Main contactor replaced.",
        )

    def test_safety_cues_are_detected_in_french_and_german(self):
        self.assertEqual(
            self.assist.suggest_urgency("Fuite importante sous la machine.")["level"],
            "soon",
        )
        self.assertEqual(
            self.assist.suggest_urgency("Rauch und Funken am Gerät.")["level"],
            "urgent",
        )

    def test_intake_questions_can_be_localized(self):
        french = self.assist.select_questions("not working", limit=1, language="fr")
        german = self.assist.select_questions("not working", limit=1, language="de")

        self.assertIn("Que se passe-t-il", french[0])
        self.assertIn("Was passiert", german[0])

    def test_unknown_line_is_present_and_probabilities_sum_to_one(self):
        causes, _ = self.assist.rank_causes(
            "mystery problem",
            "Aerial Platform AP",
            "AP-120",
        )
        self.assertEqual(causes[-1]["cause"], "other / unknown")
        self.assertAlmostEqual(sum(item["probability"] for item in causes), 1.0)

    def test_billing_case_is_flagged_non_technical(self):
        result = self.assist.analyze(
            "The invoice is wrong and I need billing callback",
            "Air Compressor CX",
        )
        self.assertTrue(result["flags"]["non_technical"])

    def test_questions_are_a_separate_intake_stage(self):
        questions = self.assist.select_questions("The compressor overheats")
        self.assertGreaterEqual(len(questions), 1)
        self.assertLessEqual(len(questions), 3)

        analysis = self.assist.analyze(
            "The compressor overheats",
            "Air Compressor CX",
        )
        self.assertNotIn("questions", analysis)
        self.assertIn("ranked_causes", analysis)
        self.assertIn("urgency", analysis)

    def test_questions_do_not_repeat_details_from_customer_description(self):
        description = "Chiller short cycling, compressor cuts out after 2-3 minutes. Panel shows LP-01."
        questions = self.assist.select_questions(description)
        normalized_questions = [question.lower() for question in questions]

        self.assertTrue(any("restart" in question for question in normalized_questions))
        self.assertTrue(any("error code appear" in question for question in normalized_questions))
        self.assertFalse(any("exact error code" in question for question in normalized_questions))
        self.assertFalse(any("control panel" in question for question in normalized_questions))
        self.assertFalse(any("stop or work normally" in question for question in normalized_questions))

    def test_vague_description_gets_distinct_adaptive_questions(self):
        first_question = self.assist.select_questions("not working", limit=1)
        next_questions = self.assist.select_questions(
            "not working yesterday",
            limit=2,
            previously_asked=first_question,
        )

        self.assertIn("What happens when you try to use the equipment?", first_question)
        self.assertTrue(next_questions)
        self.assertNotIn(first_question[0], next_questions)
        self.assertIn("power on", next_questions[0].lower())

    def test_customer_answers_refine_dispatcher_analysis(self):
        result = self.assist.analyze(
            "The compressor has a problem",
            "Air Compressor CX",
            answers=["It overheats and shows error E-207."],
        )
        self.assertEqual(result["matching_cases"][0]["case_id"], "C-48899")
        self.assertEqual(
            result["customer_answers"],
            ["It overheats and shows error E-207."],
        )

    def test_analysis_rejects_more_than_three_answers(self):
        with self.assertRaisesRegex(ValueError, "at most 3"):
            self.assist.analyze(
                "The compressor has a problem",
                "Air Compressor CX",
                answers=["one", "two", "three", "four"],
            )

    def test_root_serves_customer_chat_and_api_index_remains_available(self):
        response = root()
        self.assertEqual(Path(response.path), Path(__file__).with_name("chat.html"))
        self.assertEqual(api_index()["docs"], "/docs")

    def test_customer_chat_collects_answers_then_queues_dispatcher_analysis(self):
        with patch("app.gemini_enricher", None):
            background_tasks = BackgroundTasks()
            response = chat(CustomerChatRequest(
                message="The compressor overheats and shows an error",
                equipment_family="Air Compressor CX",
            ), background_tasks)
            conversation_id = response["conversation_id"]
            self.assertEqual(response["status"], "awaiting_answer")
            self.assertNotIn("ranked_causes", response)
            questions_asked = [response["message"]]

            while response["status"] == "awaiting_answer":
                background_tasks = BackgroundTasks()
                response = chat(CustomerChatRequest(
                    conversation_id=conversation_id,
                    message="It overheats and shows error E-207.",
                ), background_tasks)
                if response["status"] == "awaiting_answer":
                    questions_asked.append(response["message"])

            self.assertEqual(response["status"], "processing")
            self.assertLessEqual(len(questions_asked), 3)
            self.assertEqual(len({question.casefold() for question in questions_asked}), len(questions_asked))
            self.assertEqual(len(background_tasks.tasks), 1)
            self.assertEqual(
                get_dispatcher_case(conversation_id)["case_status"],
                "processing",
            )
            process_conversation(conversation_id)

        self.assertNotIn("ranked_causes", response)
        dispatcher_case = get_dispatcher_case(conversation_id)
        self.assertEqual(dispatcher_case["case_status"], "complete")
        self.assertIn("ranked_causes", dispatcher_case)
        self.assertIn("urgency", dispatcher_case)
        self.assertEqual(
            dispatcher_case["matching_cases"][0]["case_id"],
            "C-48899",
        )

    def test_chat_uses_selected_language_for_follow_up_questions(self):
        response = chat(CustomerChatRequest(
            message="Ne fonctionne pas",
            equipment_family="Air Compressor CX",
            language="fr",
        ), BackgroundTasks())
        self.assertIn("Que se passe-t-il", response["message"])

        response = chat(CustomerChatRequest(
            conversation_id=response["conversation_id"],
            message="Le compresseur ne démarre pas.",
        ), BackgroundTasks())
        self.assertIn("panneau de commande", response["message"])

    def test_german_power_on_chat_asks_onset_then_panel_details(self):
        response = chat(CustomerChatRequest(
            message="lässt sich nicht einschalten",
            equipment_family="Air Compressor CX",
            language="de",
        ), BackgroundTasks())
        self.assertIn("Wann ist Ihnen", response["message"])

        response = chat(CustomerChatRequest(
            conversation_id=response["conversation_id"],
            message="gestern",
        ), BackgroundTasks())
        self.assertIn("Bedienfeld", response["message"])

    def test_analysis_reports_gemini_not_configured_explicitly(self):
        with patch.dict(
            "os.environ",
            {"GEMINI_API_KEY": "", "GEMINI_ALLOW_CUSTOMER_DATA": ""},
        ), patch("app.gemini_enricher", None):
            result = analyze_for_dispatcher(
                "Compressor overheats",
                "Air Compressor CX",
            )
        self.assertEqual(
            result["gemini_enrichment"],
            {"status": "not_configured"},
        )

    def test_customer_data_consent_is_required_before_gemini_is_enabled(self):
        with patch.dict(
            "os.environ",
            {
                "GEMINI_API_KEY": "test-key",
                "GEMINI_ALLOW_CUSTOMER_DATA": "false",
            },
        ):
            self.assertEqual(
                gemini_disabled_status(),
                "disabled_data_consent",
            )

    def test_analysis_includes_gemini_insights_without_changing_cause_ranking(self):
        class FakeEnricher:
            model = "gemini-test"

            def enrich(self, analysis):
                self.analysis = analysis
                return DispatcherInsights(
                    dispatcher_summary="The compressor overheats during operation.",
                    supporting_evidence=["The customer reports overheating."],
                    recommended_checks=["Record the operating conditions."],
                    uncertainties=["The operating load is unknown."],
                )

        fake_enricher = FakeEnricher()
        with patch("app.gemini_enricher", fake_enricher):
            result = analyze_for_dispatcher(
                "Compressor overheats",
                "Air Compressor CX",
            )

        self.assertEqual(result["gemini_enrichment"]["status"], "complete")
        self.assertEqual(
            result["gemini_enrichment"]["dispatcher_summary"],
            "The compressor overheats during operation.",
        )
        self.assertEqual(
            result["ranked_causes"],
            self.assist.analyze(
                "Compressor overheats",
                "Air Compressor CX",
            )["ranked_causes"],
        )
        self.assertIn("ranked_causes", fake_enricher.analysis)

    def test_gemini_failure_uses_rule_based_analysis(self):
        class FailingEnricher:
            model = "gemini-test"

            def enrich(self, analysis):
                self.analysis = analysis
                raise GeminiEnrichmentError("Gemini API request failed.")

        with patch("app.gemini_enricher", FailingEnricher()):
            result = analyze_for_dispatcher(
                "Compressor overheats",
                "Air Compressor CX",
            )

        self.assertEqual(result["gemini_enrichment"]["status"], "unavailable")
        self.assertIn("ranked_causes", result)

    def test_customer_chat_completes_when_gemini_is_unavailable(self):
        class FailingEnricher:
            model = "gemini-test"

            def enrich(self, analysis):
                self.analysis = analysis
                raise TimeoutError("AI provider request timed out.")

        response = chat(CustomerChatRequest(
            message="Compressor overheats and shows error E-207.",
            equipment_family="Air Compressor CX",
        ), BackgroundTasks())
        conversation_id = response["conversation_id"]
        questions_asked = 1

        with patch("app.gemini_enricher", FailingEnricher()):
            while response["status"] == "awaiting_answer":
                background_tasks = BackgroundTasks()
                response = chat(CustomerChatRequest(
                    conversation_id=conversation_id,
                    message="It overheats after 20 minutes.",
                ), background_tasks)
                if response["status"] == "awaiting_answer":
                    questions_asked += 1

            self.assertEqual(response["status"], "processing")
            process_conversation(conversation_id)

        self.assertEqual(response["status"], "processing")
        dispatcher_case = get_dispatcher_case(conversation_id)
        self.assertEqual(dispatcher_case["case_status"], "complete")
        self.assertEqual(
            dispatcher_case["gemini_enrichment"]["status"],
            "unavailable",
        )
        self.assertIn("ranked_causes", dispatcher_case)
        self.assertIn("urgency", dispatcher_case)
        self.assertEqual(len(dispatcher_case["customer_answers"]), questions_asked)

    def test_vague_customer_chat_collects_up_to_three_distinct_answers(self):
        with patch("app.gemini_enricher", None):
            background_tasks = BackgroundTasks()
            response = chat(CustomerChatRequest(
                message="not working",
                equipment_family="Air Compressor CX",
            ), background_tasks)
            conversation_id = response["conversation_id"]
            questions = [response["message"]]
            answers = ["yesterday", "It does not power on."]

            for answer in answers:
                background_tasks = BackgroundTasks()
                response = chat(CustomerChatRequest(
                    conversation_id=conversation_id,
                    message=answer,
                ), background_tasks)
                questions.append(response["message"])
                self.assertEqual(response["status"], "awaiting_answer")

            background_tasks = BackgroundTasks()
            response = chat(CustomerChatRequest(
                conversation_id=conversation_id,
                message="No lights or error codes on the panel.",
            ), background_tasks)
            self.assertEqual(response["status"], "processing")
            self.assertEqual(len(background_tasks.tasks), 1)
            process_conversation(conversation_id)

        self.assertEqual(len(questions), 3)
        self.assertEqual(len({question.casefold() for question in questions}), 3)
        case = get_dispatcher_case(conversation_id)
        self.assertEqual(len(case["customer_answers"]), 3)
        self.assertEqual(case["case_status"], "complete")

    def test_gemini_enricher_validates_structured_dispatcher_brief(self):
        class FakeInteractions:
            request = None

            def create(self, **kwargs):
                self.request = kwargs
                return Interaction.model_validate({
                    "status": "completed",
                    "steps": [{
                        "type": "model_output",
                        "content": [{
                            "type": "text",
                            "text": (
                                '{"dispatcher_summary":"Likely cooling issue.",'
                                '"supporting_evidence":["Overheats after 20 minutes."],'
                                '"recommended_checks":["Check airflow."],'
                                '"uncertainties":["Operating load is unknown."]}'
                            ),
                        }],
                    }],
                })

        fake_interactions = FakeInteractions()
        fake_client = type("FakeClient", (), {"interactions": fake_interactions})()
        with patch("gemini_enrichment.genai.Client", return_value=fake_client):
            enricher = GeminiEnricher("test-key")
            result = enricher.enrich({
                "description": "Compressor overheats after 20 minutes.",
                "ranked_causes": [],
                "matching_cases": [],
            })

        self.assertEqual(result.dispatcher_summary, "Likely cooling issue.")
        request = fake_interactions.request
        self.assertIsNotNone(request)
        assert request is not None
        self.assertFalse(request["store"])
        self.assertFalse(request["stream"])
        self.assertIn(
            "Compressor overheats after 20 minutes.",
            request["input"],
        )

    def test_gemini_enricher_retries_transient_503_responses(self):
        class FakeInteractions:
            calls = 0
            request = None

            def create(self, **kwargs):
                self.request = kwargs
                self.calls += 1
                if self.calls < 3:
                    response = httpx.Response(
                        503,
                        request=httpx.Request("POST", "https://example.test"),
                    )
                    raise InternalServerError(
                        "temporary outage",
                        response=response,
                        body={"error": {"code": 503}},
                    )
                return Interaction.model_validate({
                    "status": "completed",
                    "steps": [{
                        "type": "model_output",
                        "content": [{
                            "type": "text",
                            "text": (
                                '{"dispatcher_summary":"Recovered.",'
                                '"supporting_evidence":[],"recommended_checks":[],'
                                '"uncertainties":[]}'
                            ),
                        }],
                    }],
                })

        interactions = FakeInteractions()
        fake_client = type("FakeClient", (), {"interactions": interactions})()
        with patch("gemini_enrichment.genai.Client", return_value=fake_client):
            with patch("gemini_enrichment.time.sleep") as sleep:
                enricher = GeminiEnricher("test-key")
                result = enricher.enrich({
                    "description": "Compressor overheats.",
                    "ranked_causes": [],
                    "matching_cases": [],
                })

        self.assertEqual(result.dispatcher_summary, "Recovered.")
        self.assertEqual(interactions.calls, 3)
        self.assertEqual(sleep.call_count, 2)
        request = interactions.request
        self.assertIsNotNone(request)
        assert request is not None
        self.assertFalse(request["stream"])


if __name__ == "__main__":
    unittest.main()