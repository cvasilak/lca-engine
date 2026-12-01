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


class CandidateScoringTests(unittest.TestCase):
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
        self.scorer = patch.object(self.module, "_scoring_llm").start()
        self.addCleanup(patch.stopall)

    def score(self, candidate_id="CAND-71001", job_id="JOB-10001"):
        return self.module.score_candidate.invoke(
            {"candidate_id": candidate_id, "job_id": job_id}
        )

    def test_scoring_by_ids_uses_full_current_profile_and_posting(self):
        candidate_id = "CAND-71001"
        source = self.module.data_service.get_candidate_record(candidate_id)
        expected = {key: source[key] for key in (
            "name", "work_history", "education", "skills", "years_experience"
        )}
        expected["candidate_id"] = candidate_id
        result = self.module.CandidateScore(
            score=75, justification="Fit based on the full profile.",
            rubric_breakdown=self.module.RubricBreakdown(
                experience=75, skills_match=75, seniority_fit=75
            ),
        )
        self.scorer.invoke.return_value = result
        with patch.dict(self.module.data_service._PROFILES, {
            candidate_id: {"candidate_id": candidate_id, "skills": ["Stale skill"]}
        }, clear=True):
            self.assertEqual(self.score(), result.model_dump())
            profile = self.module.build_candidate_profile.invoke(
                {"candidate_id": candidate_id}
            )
        messages = self.scorer.invoke.call_args.args[0]
        job_json, profile_json = messages[1]["content"].split("\n\nCandidate profile:\n")
        self.assertEqual(json.loads(profile_json), expected)
        self.assertEqual(profile, {"candidate_profile": expected, "found": True})
        self.assertEqual(
            json.loads(job_json.removeprefix("Job description:\n")),
            self.module.data_service.get_job_posting("JOB-10001"),
        )
        self.scorer.invoke.assert_called_once()

    def test_unknown_job_returns_error_without_scoring(self):
        self.assertEqual(self.score(job_id="JOB-MISSING"), {
            "score": None, "error": "Job posting not found."
        })
        self.scorer.invoke.assert_not_called()

    def test_invalid_posting_returns_error_without_scoring(self):
        with patch.object(self.module.data_service, "get_job_posting", return_value={
            "job_id": "JOB-10001"
        }):
            self.assertEqual(self.score(), {
                "score": None, "error": "Cannot score without a valid job description."
            })
        self.scorer.invoke.assert_not_called()

    def test_unknown_candidate_returns_error_without_scoring(self):
        self.assertEqual(self.score(candidate_id="CAND-MISSING"), {
            "score": None, "error": "Candidate not found."
        })
        self.scorer.invoke.assert_not_called()
        self.assertEqual(self.module.build_candidate_profile.invoke({
            "candidate_id": "CAND-MISSING"
        }), {"candidate_profile": None, "found": False})


if __name__ == "__main__":
    unittest.main()
