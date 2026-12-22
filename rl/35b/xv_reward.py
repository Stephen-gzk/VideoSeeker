#!/usr/bin/env python3
"""Custom reward function for cross-video tool-agent GRPO training.

Loaded by verl via::

    reward.custom_reward_function.path=.../xv_rl/xv_reward.py
    reward.custom_reward_function.name=compute_score

Reward = answer correctness, gated by trajectory discipline::

    score = correctness * format_ok * gate_ok

- ``gate_ok``  — tool-usage gates matching the SFT acceptance requirement
  (system prompt: answers accepted only after >=1 successful choose_frames or
  compare call AND >=1 note). Read from ``extra_info["xv_state"]``, which the
  XV tools maintain in ``agent_data.extra_fields`` and verl's v1 reward loop
  merges into extra_info via ``tool_extra_fields``. A rollout that never
  successfully calls a tool has no xv_state -> gate fails -> score 0.
- ``format_ok`` — the LAST <answer> block exists, nothing but whitespace
  follows it, and its content strictly matches the required per-type format
  ("EXACTLY" per the prompt): single letter / digits-comma list / full
  ``a->b->c`` order / ``[start, end]`` interval.

Correctness per ``reward_spec`` (eval_protocol_v1 aligned):

- exact_match_letter            : option letter equality -> {0, 1}
- exact_set_match               : integer set equality   -> {0, 1}
- sequence_exact /
  sequence_exact_or_kendall_tau : exact order match -> {0, 1}. Kendall tau is
                                  reported as a DIAGNOSTIC column only (never
                                  enters the score) unless XV_SEQ_PARTIAL=tau.
- iou_continuous                : continuous interval IoU in [0, 1]
- llm_judge                     : scoring-points coverage via external judge
                                  (XV_JUDGE_URLS); hardened + clamped to [0,1].
                                  Round-1 data prep excludes these by default.

Env knobs:
    XV_REQUIRE_TOOLS   "1" (default) enforce tool gates; "0" disable
    XV_STRICT_FORMAT   "1" (default) strict answer format; "0" legacy lenient
    XV_SEQ_PARTIAL     "strict" (default) or "tau" (max(0, tau) partial credit)
    XV_JUDGE_URLS      comma-separated OpenAI-compatible chat endpoints
    XV_JUDGE_MODEL     judge model name (default Kimi-K3 path)
    XV_JUDGE_TIMEOUT   per-request timeout seconds (default 120)

``compute_score`` never raises: any internal error returns a zero score with
consistent keys (verl's reward loop does not guard non-Timeout exceptions).
"""

import hashlib
import json
import os
import random
import re
import threading
from typing import Any, Optional

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

STRICT_PATTERNS = {
    "exact_match_letter": re.compile(r"^([A-H])\.?$"),
    "exact_set_match": re.compile(r"^\d+(?:\s*,\s*\d+)*$"),
    "sequence": re.compile(r"^\d+(?:\s*->\s*\d+)+$"),
    "iou_continuous": re.compile(r"^\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]$"),
}

JUDGE_PROMPT = """You are a strict grader for an open-ended video-understanding question.

Question:
{question}

Reference answer (ground truth):
{gt}

Scoring points (the reference facts that a correct answer should cover):
{points}

Candidate answer to grade:
{cand}

For EACH scoring point, judge:
- covered: does the candidate answer address this point at all (1) or omit it (0)?
- correct: is what the candidate says about this point factually consistent with the reference (1) or wrong/contradictory (0)? If not covered, correct must be 0.

Be strict on facts but tolerant of wording: synonyms, paraphrases, different granularity or extra detail are fine as long as the meaning matches the reference.

Output ONLY a JSON object, no other text:
{{"points": [{{"idx": 1, "covered": 0 or 1, "correct": 0 or 1, "why": "<=15 words"}}, ...]}}"""

HOLISTIC_PROMPT = """You are a strict grader for an open-ended video-understanding question.

Question:
{question}

Reference answer (ground truth):
{gt}

Candidate answer to grade:
{cand}

Judge whether the candidate answer is factually consistent with the reference answer on its main claims (paraphrase is fine, contradictions are not).

Output ONLY a JSON object, no other text:
{{"equivalent": 0 or 1, "why": "<=20 words"}}"""


# ─────────────────────────── config helpers ───────────────────────────

def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default) not in ("0", "false", "False", "off", "")


def _get(extra_info: Any, key: str, default=None):
    if extra_info is None:
        return default
    if isinstance(extra_info, dict):
        val = extra_info.get(key, default)
    else:
        val = getattr(extra_info, key, default)
    return default if val is None else val


# ─────────────────────────── answer parsing ───────────────────────────

def extract_answer(solution_str: str) -> tuple[Optional[str], bool]:
    """Return (last <answer> content, clean_tail).

    ``clean_tail`` is True when nothing but whitespace follows the final
    </answer> — a well-formed final turn ends at </answer>, so trailing text
    is a format violation.
    """
    if not solution_str:
        return None, False
    matches = list(ANSWER_RE.finditer(solution_str))
    if not matches:
        return None, False
    last = matches[-1]
    ans = last.group(1).strip()
    tail = solution_str[last.end():]
    return (ans or None), (tail.strip() == "")


def _norm_letter_lenient(s: str) -> str:
    s = (s or "").strip().strip(".。'\"()").upper()
    m = re.match(r"^([A-H])\b", s)
    return m.group(1) if m else s[:1]


def _norm_numset(s: str) -> tuple:
    return tuple(sorted(set(re.findall(r"\d+", s or ""))))


def _to_numset_equiv(s: str) -> set:
    """Numbers if present, else letters mapped A=1, B=2, ... (traj_v2 parity)."""
    s = str(s or "")
    ns = set(re.findall(r"\d+", s))
    if ns:
        return ns
    return {str(ord(c) - 64) for c in re.findall(r"[A-F]", s.upper())}


def _norm_order(s: str) -> list:
    return re.findall(r"\d+", s or "")


def _parse_interval(s: str) -> Optional[list]:
    nums = re.findall(r"-?\d+(?:\.\d+)?", s or "")
    if len(nums) >= 2:
        a, b = float(nums[0]), float(nums[1])
        return [min(a, b), max(a, b)]
    return None


def interval_iou(a: list, b: list) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def kendall_tau(pred: list, gold: list) -> float:
    """Kendall tau in [-1, 1] between two same-element orderings."""
    pos = {v: i for i, v in enumerate(pred)}
    n = len(gold)
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = pos[gold[i]] - pos[gold[j]]
            if d < 0:
                concordant += 1
            elif d > 0:
                discordant += 1
    total = n * (n - 1) // 2
    return (concordant - discordant) / total if total else 0.0


def strict_format_ok(rtype: str, answer: str) -> bool:
    if rtype in ("sequence_exact", "sequence_exact_or_kendall_tau"):
        pat = STRICT_PATTERNS["sequence"]
    elif rtype == "llm_judge":
        return bool(answer.strip())
    else:
        pat = STRICT_PATTERNS.get(rtype)
        if pat is None:
            return bool(answer.strip())
    return bool(pat.match(answer.strip()))


# ─────────────────────────── tool-usage gates ───────────────────────────

def tool_gate_ok(extra_info: Any) -> tuple[bool, dict]:
    """v3 acceptance gate: >=1 successful visual call (choose_frames/compare).

    The v3 "record-on-discovery" SFT prompt dropped the note requirement from
    the acceptance rule (Discipline #7); note quality is shaped by a soft
    bonus (note_pattern_bonus) instead of a hard gate. Set XV_REQUIRE_NOTE=1
    to restore the old v2 hard gate (visual AND note).

    xv_state is created by the tools on the first SUCCESSFUL call, so a
    missing/empty state means the gate fails.
    """
    xv_state = _get(extra_info, "xv_state") or {}
    calls = xv_state.get("calls") or {}
    try:
        visual = int(calls.get("choose_frames", 0)) + int(calls.get("compare", 0))
        notes = int(calls.get("note", 0))
    except (TypeError, ValueError):
        visual, notes = 0, 0
    ok = visual >= 1
    if _flag("XV_REQUIRE_NOTE", "0"):
        ok = ok and notes >= 1
    return ok, {"visual_calls": visual, "note_calls": notes}


def note_pattern_bonus(extra_info: Any) -> float:
    """Record-on-discovery process bonus (traj_v2 run_gen._note_pattern_ok).

    tools_used is the chronological list of SUCCESSFUL tool calls. Pattern is
    ok when notes exist and either (a) only one visual call happened (single
    verification: [visual, note, answer]) or (b) some note precedes the LAST
    visual call (i.e. notes were not all hoarded at the end). Returns 1.0/0.0;
    scaled by XV_NOTE_BONUS (default 0.05) in the score. The <=5 note budget
    caps farming.
    """
    xv_state = _get(extra_info, "xv_state") or {}
    seq = xv_state.get("tools_used") or []
    notes = [i for i, t in enumerate(seq) if t == "note"]
    visuals = [i for i, t in enumerate(seq) if t != "note"]
    if not notes or not visuals:
        return 0.0
    if len(visuals) == 1:
        return 1.0
    return 1.0 if any(i < visuals[-1] for i in notes) else 0.0


# ─────────────────────────── LLM judge (hardened) ───────────────────────────

_judge_lock = threading.Lock()
_judge_cache: dict = {}
_JUDGE_CACHE_MAX = 4096


def _judge_endpoints() -> list:
    urls = os.environ.get("XV_JUDGE_URLS", "").strip()
    return [u.strip() for u in urls.split(",") if u.strip()]


# Qwen3.8 judges occasionally drop the "{" that opens a list item; recover per-point fields directly
_POINT_FIELDS_RE = re.compile(r'"idx"\s*:\s*"?(\d+)"?\s*,\s*"covered"\s*:\s*"?([01])"?\s*,\s*"correct"\s*:\s*"?([01])"?')


def _parse_judge_json(content: str) -> Optional[dict]:
    # Prefer the greedy first{..}last span; thinking-style preambles
    # can echo example JSON before the verdict, so fall back to the
    # LAST balanced candidate.
    obj = None
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            for cand in reversed(re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", content)):
                try:
                    obj = json.loads(cand)
                    break
                except json.JSONDecodeError:
                    continue
    if not (isinstance(obj, dict) and "points" in obj) and '"points"' in content:
        pts = [{"idx": int(i), "covered": int(cv), "correct": int(cr)}
               for i, cv, cr in _POINT_FIELDS_RE.findall(content)]
        if pts:
            obj = {"points": pts}
    return obj


def _call_judge(prompt: str) -> Optional[dict]:
    endpoints = _judge_endpoints()
    if not endpoints:
        return None
    try:
        import requests

        model = os.environ.get("XV_JUDGE_MODEL", "Qwen3.8-27B")
        timeout = float(os.environ.get("XV_JUDGE_TIMEOUT", 120))
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            # thinking judges may burn 1-2k tokens on reasoning before the JSON
            "max_tokens": 6000,
            # vLLM/sglang: suppress native thinking so the reply is pure JSON
            # (verified against Qwen3.6-27B; harmless if the server ignores it)
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for url in random.sample(endpoints, len(endpoints))[:3]:
            try:
                resp = requests.post(url, json=payload, timeout=timeout)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"] or ""
                obj = _parse_judge_json(content)
                if obj is not None:
                    return obj
            except Exception:
                continue
    except Exception:
        pass
    return None


def _safe01(val: Any) -> int:
    """Coerce judge output to {0, 1}; anything unparseable counts as 0."""
    if isinstance(val, bool):
        return int(val)
    try:
        return 1 if int(val) == 1 else 0
    except (TypeError, ValueError):
        return 0


def _validate_points(obj: dict, n_points: int) -> Optional[float]:
    """Schema-validate the judge JSON. Returns score in [0,1] or None if invalid.

    Requirements: ``points`` is a list of dicts; idx values are deduplicated
    (first occurrence wins) and only idx in [1, n_points] count; score is the
    fraction of valid points with covered==1 and correct==1, clamped to [0,1].
    """
    pts = obj.get("points")
    if not isinstance(pts, list) or not pts:
        return None
    seen: set = set()
    good = 0
    for p in pts:
        if not isinstance(p, dict):
            continue
        try:
            idx = int(p.get("idx", -1))
        except (TypeError, ValueError):
            continue
        if idx < 1 or idx > n_points or idx in seen:
            continue
        seen.add(idx)
        if _safe01(p.get("covered", 0)) and _safe01(p.get("correct", 0)):
            good += 1
    if not seen:
        return None
    return max(0.0, min(1.0, good / n_points))


def llm_judge_score(question: str, gt: str, cand: str, scoring_points: list) -> tuple:
    """Returns (score in [0,1], judged flag). Only successful judgments are cached."""
    key_src = json.dumps([question, gt, scoring_points, cand], ensure_ascii=False, sort_keys=True)
    cache_key = hashlib.sha1(key_src.encode()).hexdigest()
    with _judge_lock:
        if cache_key in _judge_cache:
            return _judge_cache[cache_key]

    if scoring_points:
        prompt = JUDGE_PROMPT.format(
            question=question, gt=gt,
            points="\n".join(f"{i}. {p}" for i, p in enumerate(scoring_points, 1)),
            cand=cand)
    else:
        prompt = HOLISTIC_PROMPT.format(question=question, gt=gt, cand=cand)

    obj = _call_judge(prompt)
    result = None
    if obj is not None:
        try:
            if scoring_points:
                score = _validate_points(obj, len(scoring_points))
                if score is not None:
                    result = (score, 1.0)
            else:
                result = (float(_safe01(obj.get("equivalent", 0))), 1.0)
        except Exception:
            result = None

    if result is None:
        # transient failure / invalid judge output: do NOT cache
        return 0.0, 0.0

    with _judge_lock:
        if len(_judge_cache) >= _JUDGE_CACHE_MAX:
            _judge_cache.clear()
        _judge_cache[cache_key] = result
    return result


# ─────────────────────────── main entry ───────────────────────────

_ZERO = {"score": 0.0, "acc": 0.0, "format_ok": 0.0, "gate_ok": 0.0,
         "visual_calls": 0.0, "note_calls": 0.0, "note_pattern": 0.0,
         "tau": 0.0, "judged": 1.0}


def compute_score(data_source: str, solution_str: str, ground_truth: str,
                  extra_info: Any = None, **kwargs) -> dict:
    try:
        return _compute_score(data_source, solution_str, ground_truth, extra_info)
    except Exception:
        # never propagate: verl's reward loop only guards timeouts
        return dict(_ZERO)


def _compute_score(data_source: str, solution_str: str, ground_truth: str,
                   extra_info: Any = None) -> dict:
    require_tools = _flag("XV_REQUIRE_TOOLS", "1")
    strict_format = _flag("XV_STRICT_FORMAT", "1")

    reward_spec = _get(extra_info, "reward_spec", "{}")
    if isinstance(reward_spec, str):
        try:
            reward_spec = json.loads(reward_spec)
        except json.JSONDecodeError:
            reward_spec = {}
    rtype = (reward_spec or {}).get("type", "exact_match_letter")
    gt = ground_truth if isinstance(ground_truth, str) else json.dumps(ground_truth, ensure_ascii=False)

    gate_ok, gate_detail = tool_gate_ok(extra_info)
    if not require_tools:
        gate_ok = True

    out = dict(_ZERO)
    out["gate_ok"] = float(gate_ok)
    out["visual_calls"] = float(gate_detail["visual_calls"])
    out["note_calls"] = float(gate_detail["note_calls"])

    answer, clean_tail = extract_answer(solution_str)
    if answer is None:
        return out

    format_ok = True
    if strict_format:
        format_ok = clean_tail and strict_format_ok(rtype, answer)
    out["format_ok"] = float(format_ok)

    # correctness (computed on the answer content; 0 if format failed under strict mode)
    acc, tau, judged = 0.0, 0.0, 1.0
    if format_ok:
        if rtype == "exact_match_letter":
            pred = answer.strip().rstrip(".").upper() if strict_format else _norm_letter_lenient(answer)
            acc = float(pred == _norm_letter_lenient(gt))

        elif rtype == "exact_set_match":
            # multi_choice letter<->number equivalence (traj_v2 evaluate_answer
            # fix): GT may be stored as letters (A=1, B=2, ...) while the
            # answer format is numbers, or vice versa. Set equality after
            # normalizing both sides to numbers.
            acc = float(_norm_numset(answer) == _norm_numset(gt))
            if not acc:
                pn, gn = _to_numset_equiv(answer), _to_numset_equiv(gt)
                acc = float(bool(gn) and pn == gn)

        elif rtype in ("sequence_exact", "sequence_exact_or_kendall_tau"):
            pred, gold = _norm_order(answer), _norm_order(gt)
            exact = float(pred == gold and len(gold) > 0)
            acc = exact
            if sorted(pred) == sorted(gold) and len(gold) > 1:
                tau = kendall_tau(pred, gold)  # diagnostic only by default
            if (rtype == "sequence_exact_or_kendall_tau"
                    and os.environ.get("XV_SEQ_PARTIAL", "strict") == "tau" and not exact):
                acc = max(0.0, tau) if sorted(pred) == sorted(gold) else 0.0

        elif rtype == "iou_continuous":
            gi, pi = _parse_interval(gt), _parse_interval(answer)
            acc = interval_iou(pi, gi) if (gi is not None and pi is not None) else 0.0

        elif rtype == "llm_judge":
            question = _get(extra_info, "question", "")
            scoring_points = _get(extra_info, "scoring_points")
            if isinstance(scoring_points, str):
                try:
                    scoring_points = json.loads(scoring_points)
                except json.JSONDecodeError:
                    scoring_points = None
            acc, judged = llm_judge_score(question, gt, answer, list(scoring_points or []))

        else:
            acc = float(answer.strip() == gt.strip())

    out["acc"] = float(max(0.0, min(1.0, acc)))
    out["tau"] = float(tau)
    out["judged"] = float(judged)
    # Record-on-discovery process shaping (v3): small additive bonus for the
    # correct note pattern, gated on a well-formed, tool-verified trajectory
    # so it can't reward garbage. GRPO advantages are group-normalized, so the
    # >1.0 ceiling (max 1 + bonus) is harmless.
    note_bonus = float(os.environ.get("XV_NOTE_BONUS", "0.05"))
    out["note_pattern"] = note_pattern_bonus(extra_info)
    out["score"] = (out["acc"] + note_bonus * out["note_pattern"]) \
        * out["format_ok"] * out["gate_ok"]
    return out
