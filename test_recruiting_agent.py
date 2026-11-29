import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "LANGSMITH_TRACING": "false"}):
    recruiting = importlib.import_module("recruiting_agent.recruiting_agent")


class RecruiterContextTests(unittest.TestCase):
    def test_signed_in_identity_is_available_before_model_and_matches_sender(self):
        for recruiter in recruiting.RECRUITER_IDS:
            with self.subTest(user_id=recruiter["recruiter_id"]):
                def invoke(inputs, config):
                    context, request = inputs["messages"]
                    self.assertEqual(context["role"], "system")
                    self.assertIn(recruiter["name"], context["content"])
                    self.assertIn(recruiter["email"], context["content"])
                    self.assertIn(recruiter["recruiter_id"], context["content"])
                    self.assertEqual(request, {"role": "user", "content": "Email the candidate"})
                    sent = recruiting.send_candidate_email.invoke(
                        {
                            "candidate": {"name": "Candidate", "email": "candidate@example.com"},
                            "subject": "Interview",
                            "body": "Best, " + recruiter["name"],
                        },
                        config=config,
                    )
                    self.assertEqual(sent["from"], recruiter["email"])
                    self.assertEqual(sent["from_name"], recruiter["name"])
                    self.assertTrue(sent["body"].endswith(recruiter["name"]))
                    return {"messages": [SimpleNamespace(content="sent")]}

                with patch.object(recruiting.recruiting_agent, "invoke", side_effect=invoke):
                    self.assertEqual(
                        recruiting.run_agent("Email the candidate", user_id=recruiter["recruiter_id"]),
                        "sent",
                    )

    def test_default_recruiter_is_resolved_before_invocation(self):
        recruiter = recruiting.RECRUITER_IDS[0]
        with (
            patch.object(recruiting.random, "choice", return_value=recruiter),
            patch.object(recruiting.recruiting_agent, "invoke") as invoke,
        ):
            invoke.return_value = {"messages": [SimpleNamespace(content="done")]}
            recruiting.run_agent("Hello")
        inputs = invoke.call_args.args[0]
        self.assertIn(recruiter["name"], inputs["messages"][0]["content"])
        self.assertEqual(invoke.call_args.kwargs["config"]["metadata"]["user_id"], recruiter["recruiter_id"])

    def test_unknown_recruiter_keeps_lookup_fallback(self):
        with patch.object(recruiting.recruiting_agent, "invoke") as invoke:
            invoke.return_value = {"messages": [SimpleNamespace(content="done")]}
            recruiting.run_agent("Hello", user_id="unknown")
        inputs = invoke.call_args.args[0]
        self.assertEqual(inputs["messages"][0], {
            "role": "system",
            "content": "Signed-in recruiter could not be resolved; call get_current_recruiter.",
        })
        self.assertEqual(
            recruiting.get_current_recruiter.invoke({}, config={"metadata": {"user_id": "unknown"}}),
            {"recruiter": None, "found": False},
        )


if __name__ == "__main__":
    unittest.main()
