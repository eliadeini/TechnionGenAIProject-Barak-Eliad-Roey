"""Conversation Exit Advisor.

Evaluates whether it is appropriate to end the conversation, so that
uninterested candidates (e.g. already found a job) are not unnecessarily
followed up with. Backed by a fine-tuned model trained to detect conversation
scenarios that are expected to conclude.

The model is a local Qwen2.5-0.5B with our LoRA adapter: it runs on the CPU and costs
nothing per message. Like the other advisors it inherits BaseAgent: LocalExitModel wraps
the fine-tuned model as a LangChain chat model, so it runs through the same AgentExecutor.
"""
import os
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.advisors_common import (BASE_MODEL_ID, BASE_MODEL_REVISION, EXIT_ADAPTER_DIR, AdvisorAgent,
                                 ExitAdvisorResult, format_history)

INSTRUCTIONS = """# Identity
You are the Exit Advisor of an SMS recruiting chatbot for a Python Developer position.

# Instructions
* Read the conversation and decide whether the recruiter's next message should end the conversation.
* Answer End if the candidate agreed to or named a specific interview time, or is not interested, or asked not to be contacted.
* Answer Stay in every other case: the candidate asked a question, described experience, or turned down the offered times.
* Respond with only one word: End or Stay.
"""
LABELS = ["End", "Stay"]


def normalize(text):
    """Pull one of our labels out of the model's answer."""
    for label in LABELS:
        if label.lower() in text.lower():
            return label
    return text.strip()


def predict(model, tokenizer, text):
    """One greedy answer for one conversation. Used by the advisor, the fine-tuning code and the evaluation."""
    import torch

    messages = [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=5, do_sample=False, temperature=None, top_p=None, top_k=None)
    return normalize(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))


class LocalExitModel(BaseChatModel):
    """The fine-tuned model as a LangChain chat model. It answers the last user message (the conversation)
    exactly like predict(): the same instructions as the system message, greedy decoding, 5 new tokens."""

    advisor: Any = None   # the ExitAdvisor, which loads the model on its first call

    @property
    def _llm_type(self):
        return "qwen2.5-0.5b-lora-local"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = next(m.content for m in reversed(messages) if m.type == "human")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.advisor.predict_text(text)))])


class ExitAdvisor(AdvisorAgent):
    """Confirms whether ending the conversation is the right call."""

    def __init__(self, adapter_dir=EXIT_ADAPTER_DIR, predict=None, memory=None):
        """adapter_dir=None loads the base model without fine-tuning (the baseline).
        predict: tests pass a function text -> label instead of loading the model."""
        self.adapter_dir = adapter_dir
        self.model = self.tokenizer = None
        self._predict = predict
        super().__init__(tools=[], system_prompt=INSTRUCTIONS, use_memory=False, llm=LocalExitModel(advisor=self),
                         memory=memory)

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging

        logging.set_verbosity_error()
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION)
        # EXIT_DTYPE=bfloat16 needs less memory (measured on Windows: about 2.5 GB -> 1.6 GB), for small hosts
        dtype = getattr(torch, os.getenv("EXIT_DTYPE", "float32"))
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, revision=BASE_MODEL_REVISION, dtype=dtype)
        if self.adapter_dir is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(self.adapter_dir)).merge_and_unload()
        # set only now: if the adapter failed to load, the next call tries again instead of using the base model
        self.tokenizer, self.model = tokenizer, model.eval()

    def predict_text(self, text):
        """One greedy answer for one conversation."""
        if self._predict:
            return self._predict(text)
        if self.model is None:
            self._load()   # loaded on the first call, so the app starts fast
        return predict(self.model, self.tokenizer, text)

    def ask(self, question, session_id="default"):
        """The Main Agent's tool call (as_tool): decides from the complete conversation of the session."""
        return self.consult(session_id, lambda: self.evaluate(self.conversation(session_id, question)))

    def evaluate(self, conversation) -> ExitAdvisorResult:
        """Decide whether ending the conversation is appropriate. Reads the complete conversation."""
        label = normalize(self.runnable.invoke({"input": format_history(conversation)})["output"])
        return ExitAdvisorResult(reply_text=label, should_end=label == "End")
