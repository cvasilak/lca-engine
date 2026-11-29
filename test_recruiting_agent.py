import importlib
import json
import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI


class RecruitingAgentTests(unittest.TestCase):
    def test_email_workflow_uses_only_recruiting_tools(self):
        with (
            patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "test-key",
                    "LANGSMITH_TRACING": "false",
                    "LANGSMITH_GATEWAY": "false",
                },
            ),
            patch("dotenv.load_dotenv"),
        ):
            agent = importlib.import_module("recruiting_agent.recruiting_agent")
            recruiter = agent.RECRUITER_IDS[0]
            candidate_id = next(iter(agent.data_service.CANDIDATES))
            expected_tools = {
                "lookup_job_posting", "build_candidate_profile", "get_candidate",
                "send_candidate_email", "score_candidate", "add_candidate_skill",
                "get_current_recruiter",
            }
            calls = []

            def generate(model, messages, **kwargs):
                calls.append(messages)
                self.assertEqual(
                    {tool["function"]["name"] for tool in kwargs["tools"]},
                    expected_tools,
                )
                self.assertEqual(len(kwargs["tools"]), 7)
                self.assertEqual(
                    [message.content for message in messages
                     if isinstance(message, SystemMessage)],
                    [agent.SYSTEM_PROMPT],
                )
                step = len(calls)
                if step == 1:
                    name, args = "get_current_recruiter", {}
                elif step == 2:
                    record = json.loads(messages[-1].content)["recruiter"]
                    self.assertEqual(record, recruiter)
                    name, args = "get_candidate", {"candidate_id": candidate_id}
                elif step == 3:
                    candidate = json.loads(messages[-1].content)["candidate"]
                    name, args = "send_candidate_email", {
                        "candidate": candidate,
                        "subject": "Interview invitation",
                        "body": "Please join us for an interview.",
                    }
                else:
                    self.assertIsInstance(messages[-1], ToolMessage)
                    sent = json.loads(messages[-1].content)
                    self.assertEqual(sent["status"], "sent")
                    self.assertEqual(sent["from"], recruiter["email"])
                    self.assertEqual(
                        sent["to"],
                        agent.data_service.CANDIDATES[candidate_id]["email"],
                    )
                    return ChatResult(generations=[
                        ChatGeneration(message=AIMessage(content="Email sent."))
                    ])
                return ChatResult(generations=[ChatGeneration(message=AIMessage(
                    content="",
                    tool_calls=[{"name": name, "args": args, "id": str(step)}],
                ))])

            with patch.object(ChatOpenAI, "_generate", generate):
                result = agent.run_agent(
                    "Invite the candidate to interview.",
                    user_id=recruiter["recruiter_id"],
                    environment="test",
                    thread_id="test-thread",
                )
            self.assertEqual(result, "Email sent.")
            self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
