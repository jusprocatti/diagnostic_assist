from pathlib import Path
import unittest

from app import (
    CustomerChatRequest,
    api_index,
    chat,
    get_dispatcher_case,
    root,
)
from diagnostic_assist import DiagnosticAssist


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
        response = chat(CustomerChatRequest(
            message="The compressor overheats and shows an error",
            equipment_family="Air Compressor CX",
        ))
        conversation_id = response["conversation_id"]
        self.assertEqual(response["status"], "awaiting_answer")
        self.assertNotIn("ranked_causes", response)

        while response["status"] == "awaiting_answer":
            response = chat(CustomerChatRequest(
                conversation_id=conversation_id,
                message="It overheats and shows error E-207.",
            ))

        self.assertEqual(response["status"], "sent_to_dispatcher")
        self.assertNotIn("ranked_causes", response)
        dispatcher_case = get_dispatcher_case(conversation_id)
        self.assertIn("ranked_causes", dispatcher_case)
        self.assertIn("urgency", dispatcher_case)
        self.assertEqual(
            dispatcher_case["matching_cases"][0]["case_id"],
            "C-48899",
        )


if __name__ == "__main__":
    unittest.main()