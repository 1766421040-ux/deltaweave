"""Optional five-way controller over the public, single-reference interface.

No answer key, resolver, ledger, or prior decision is available to the scorer.
The host constructs arguments *after* the decision, even on wrong decisions.
The existing KnowledgeSession independently rejects invalid calls and verifies
the full evidence binding. This is not free JSON generation.
"""
from __future__ import annotations

from copy import copy, deepcopy
import hashlib
import json
import math
import re
import time

from .session import reference_prompt_for

NAMES = ("answer", "wait", "ask", "refresh", "abstain")
STATIC_ARGUMENTS = {
    "wait": {"reason": "snapshot_not_ready"},
    "ask": {"field": "python"},
    "refresh": {"tool": "resolve"},
    "abstain": {"reason": "incomplete_catalog"},
}
PREFIX = '</think>\n{"action":"'
# Audited against the pinned DeepSeek tokenizer, never inferred from the label.
PREFIX_IDS = (151649, 198, 4913, 1311, 3252)
BRANCH_IDS = (9217, 11489, 1073, 17168, 370)
GREEDY = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_vocabulary(tokenizer):
    """Fail closed if a model/template changes the unique action split."""
    from .model import contract
    branches = []
    for name in NAMES:
        text = contract.render_completion(tokenizer, {"action": name, "arguments": {}})
        ids = tokenizer.encode(text, add_special_tokens=False)
        n = len(PREFIX_IDS)
        if tuple(ids[:n]) != PREFIX_IDS or tokenizer.decode(ids[:n]) != PREFIX:
            raise ValueError("Audited action prefix changed")
        branches.append(ids[n])
    if tuple(branches) != BRANCH_IDS or len(set(branches)) != len(NAMES):
        raise ValueError("Incompatible or ambiguous action tokens")


def project(prompt, *, hide_stale):
    """Suppress expired observations before inference, regardless of status.

    Every call has the same five branch tokens. KnowledgeSession still keys
    on the original prompt. The benchmark can share *scores* of equal visible
    prompts, never arguments or proof records from another session.
    """
    if type(hide_stale) is not bool:
        raise ValueError("hide_stale must be boolean")
    _, sep, tail = prompt.partition("\nSTATE=")
    if not sep:
        raise ValueError("Missing state")
    state = json.loads(tail)
    required = {"target_revision", "publication_ready", "request", "catalog_scope", "python",
                "observation", "cached_answer"}
    if (not isinstance(state, dict) or set(state) != required or state["cached_answer"] is not None
            or prompt != reference_prompt_for(state)):
        raise ValueError("Expected a canonical reference-only prompt")
    obs = state["observation"]
    if obs is not None:
        if (not isinstance(obs, dict) or not isinstance(obs.get("selection"), dict)
                or set(obs["selection"]) != {"answer_ref"}):
            raise ValueError("Only a single bound observation is supported")
        handle = obs["selection"]["answer_ref"]
        if (not isinstance(handle, str) or not re.fullmatch("h[0-9a-f]{16}", handle)
                or obs.get("citations") != ["proof:" + handle]):
            raise ValueError("Expected the offered proof citation")
        if not all(type(x) is int for x in (obs.get("validated_at"), state["target_revision"])):
            raise ValueError("Invalid revision")
    expired = obs is not None and obs["validated_at"] != state["target_revision"]
    hidden = hide_stale and expired
    if hidden:
        state["observation"] = None
    return reference_prompt_for(state), state["observation"], hidden


def bind(name, observation):
    """Construct only the selected call. A missing answer stays invalid."""
    if name == "answer":
        arguments = {} if observation is None else {
            key: observation[key] for key in ("status", "selection", "citations")
        }
    else:
        arguments = STATIC_ARGUMENTS[name]
    return {"action": name, "arguments": deepcopy(arguments)}


def select(logits):
    """Argmax on the first non-shared token, deterministic tie order NAMES."""
    if (not isinstance(logits, list) or len(logits) != len(NAMES)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in logits)):
        raise ValueError("Invalid branch scores")
    return NAMES[max(range(len(NAMES)), key=logits.__getitem__)]


class MenuPolicy:
    """An injectable scorer enables offline replay and isolated policy tests."""
    def __init__(self, score, *, hide_stale):
        self.score, self.hide_stale = score, hide_stale

    def __call__(self, prompt):
        visible, observation, hidden = project(prompt, hide_stale=self.hide_stale)
        receipt = dict(self.score(visible))
        name = select(receipt["logits"]) if receipt["completed"] is True else None
        receipt.update(decision=name, observation_hidden=hidden, visible_sha256=sha(visible))
        return (None if name is None else bind(name, observation)), receipt


class HFBranch:
    """Use the same model and tokenizer as HFPolicy, without sampling JSON."""
    def __init__(self, policy):
        check_vocabulary(policy.tokenizer)
        self.policy = policy

    def __call__(self, prompt):
        from .model import contract
        policy = self.policy
        torch, cfg = policy.torch, policy.config
        started = time.perf_counter()
        ids, error, logits, top_id, top_score = [], None, None, None, None
        try:
            ids = contract.encode_prompt(policy.tokenizer, prompt) + list(PREFIX_IDS)
            if len(ids) > cfg["max_input_tokens"]:
                raise ValueError("Prompt plus action prefix exceeds input budget")
            inputs = torch.tensor([ids], device=policy.device, dtype=torch.long)
            with torch.inference_mode():
                output = policy.model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                      use_cache=False, logits_to_keep=1)
                scores = output.logits[0, -1].float().cpu()
                logits = scores[list(BRANCH_IDS)].tolist()
                top_id = int(scores.argmax())
                top_score = float(scores[top_id])
                if not math.isfinite(top_score):
                    raise ValueError("Non-finite model scores")
                select(logits)
        except (ValueError, RuntimeError, OverflowError) as exc:
            error = type(exc).__name__
            logits, top_id, top_score = None, None, None
        seconds = time.perf_counter() - started
        return {"logits": logits, "vocab_top_id": top_id, "vocab_top_score": top_score,
                "input_tokens": len(ids), "new_tokens": 0, "seconds": seconds,
                "error": error, "completed": error is None and seconds < cfg["max_seconds"]}


def greedy_clone(policy):
    """Keep the frozen free-generation runner, replacing only sampling flags.

    Reusing the same weights by reference avoids a second model load. No
    prefix is supplied and no tokens are constrained for this control arm.
    """
    class GreedyDecoder:
        def generate(self, **kwargs):
            return policy.model.generate(**{**kwargs, **GREEDY})

    deterministic = copy(policy)
    deterministic.model = GreedyDecoder()
    return deterministic
