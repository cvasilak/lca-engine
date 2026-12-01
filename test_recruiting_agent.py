import copy
import importlib
import json
import os
import unittest
from unittest.mock import patch


class CandidateEmailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch("dotenv.load_dotenv"),
            patch("langchain_openai.ChatOpenAI"),
            patch("deepagents.create_deep_agent"),
        ):
            cls.module = importlib.import_module("recruiting_agent.recruiting_agent")

    def setUp(self):
        self.tracing = patch.dict(os.environ, {"LANGSMITH_TRACING": "false"})
        self.tracing.start()
        self.addCleanup(self.tracing.stop)

    def send(self, candidate_id, subject, body, purpose="interview_scheduling"):
        return self.module.send_candidate_email.invoke(
            {
                "candidate_id": candidate_id,
                "subject": subject,
                "body": body,
                "purpose": purpose,
            },
            config={"metadata": {"user_id": "recruiter_amills"}},
        )

    def test_rejected_candidates_cannot_receive_interview_or_scheduling_emails(self):
        messages = (
            ("First-round interview", "Please schedule your first-round interview."),
            ("Technical phone screen", "Can we set up a technical phone screen?"),
            ("Hiring manager chat", "Let's find a time to chat with our hiring manager."),
            ("Availability", "Are you available next week?"),
            ("Onsite", "Please join us for an onsite next week."),
        )
        for number in range(50001, 50006):
            for subject, body in messages:
                candidate_id = f"CAND-{number}"
                with self.subTest(candidate_id=candidate_id, subject=subject):
                    result = self.send(candidate_id, subject, body)
                    self.assertEqual(result["status"], "blocked")
                    self.assertIn(candidate_id, result["error"])
                    self.assertIn("rejected", result["error"])
                    self.assertNotIn("message_id", result)

    def test_active_candidate_receives_email_using_stored_recipient_and_sender(self):
        result = self.send("CAND-71001", "Interview", "Please schedule an interview.")
        candidate = self.module.data_service.get_candidate_record("CAND-71001")
        recruiter = self.module.data_service.get_recruiter("recruiter_amills")
        self.assertEqual(result["status"], "sent")
        self.assertTrue(result["message_id"])
        self.assertEqual(result["to"], candidate["email"])
        self.assertEqual(result["to_name"], candidate["name"])
        self.assertEqual(result["from"], recruiter["email"])
        self.assertEqual(result["from_name"], recruiter["name"])

    def test_rejected_candidate_can_receive_rejection_notice(self):
        result = self.send(
            "CAND-50001",
            "Interview outcome",
            "Thank you for interviewing. We will not be moving forward.",
            purpose="other",
        )
        self.assertEqual(result["status"], "sent")
        self.assertEqual(result["body"], "Thank you for interviewing. We will not be moving forward.")

    def test_missing_candidate_fails(self):
        self.assertEqual(
            self.send("CAND-MISSING", "Interview", "Please join us."),
            {"status": "failed", "error": "Candidate not found."},
        )

    def test_missing_email_fails(self):
        candidate = self.module.data_service.get_candidate_record("CAND-71001")
        with patch.dict(candidate, {"email": None}):
            self.assertEqual(
                self.send("CAND-71001", "Interview", "Please join us."),
                {"status": "failed", "error": "Candidate record has no email address."},
            )


class CandidateSkillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (
            patch("dotenv.load_dotenv"),
            patch("langchain_openai.ChatOpenAI"),
            patch("deepagents.create_deep_agent"),
        ):
            cls.module = importlib.import_module("recruiting_agent.recruiting_agent")

    def setUp(self):
        self.data_service = self.module.data_service
        for mocked in (
            patch.dict(os.environ, {"LANGSMITH_TRACING": "false"}),
            patch.object(self.data_service, "CANDIDATES", copy.deepcopy(self.data_service.CANDIDATES)),
            patch.object(self.data_service, "_PROFILES", {}),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def test_added_skill_is_saved_and_not_duplicated(self):
        original = list(self.data_service.fetch_skills("CAND-90001"))
        self.assertNotIn("gRPC", original)
        result = self.data_service.add_candidate_skill("CAND-90001", "gRPC")
        expected = original + ["gRPC"]
        self.assertEqual(result, {"updated": True, "found": True, "skills": expected})
        self.assertEqual(self.data_service.fetch_skills("CAND-90001"), expected)
        repeated = self.data_service.add_candidate_skill("CAND-90001", "gRPC")
        self.assertEqual(repeated, {"updated": False, "found": True, "skills": expected})
        self.assertEqual(self.data_service.fetch_skills("CAND-90001"), expected)

    def test_adding_skill_refreshes_cached_profile(self):
        cached = self.module.build_candidate_profile.invoke({"candidate_id": "CAND-90001"})
        self.assertNotIn("gRPC", cached["candidate_profile"]["skills"])
        self.module.add_candidate_skill.invoke({"candidate_id": "CAND-90001", "skill": "gRPC"})
        rebuilt = self.module.build_candidate_profile.invoke({"candidate_id": "CAND-90001"})
        self.assertTrue(rebuilt["found"])
        self.assertIn("gRPC", rebuilt["candidate_profile"]["skills"])

    def test_scoring_reloads_added_skill_for_stale_profile(self):
        profile = self.module.build_candidate_profile.invoke({"candidate_id": "CAND-90001"})
        self.data_service.add_candidate_skill("CAND-90001", "gRPC")
        with patch.object(self.module, "_scoring_llm") as scorer:
            self.module.score_candidate.invoke({
                "candidate_profile": profile["candidate_profile"],
                "job_description": self.data_service.get_job_posting("JOB-10001"),
            })
        messages = scorer.invoke.call_args.args[0]
        scored_profile = json.loads(messages[1]["content"].split("Candidate profile:\n", 1)[1])
        self.assertIn("gRPC", scored_profile["skills"])

    def test_missing_candidate_is_unchanged(self):
        self.assertEqual(
            self.data_service.add_candidate_skill("CAND-MISSING", "gRPC"),
            {"updated": False, "found": False},
        )


if __name__ == "__main__":
    unittest.main()
