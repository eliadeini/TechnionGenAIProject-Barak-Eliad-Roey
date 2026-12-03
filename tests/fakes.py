"""The fake chat model of the tests: it plays a fixed list of answers instead of calling OpenAI."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeLLM(BaseChatModel):
    answers: list      # the AIMessages it returns, one per call: a text or a tool call
    seen: list = []    # the messages of every call, to check what the model was given

    @property
    def _llm_type(self):
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.answers.pop(0))])


def fake_llm(*answers):
    return FakeLLM(answers=list(answers))
