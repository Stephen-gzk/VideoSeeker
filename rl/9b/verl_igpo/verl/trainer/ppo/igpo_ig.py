# Copyright 2026 xv_igpo_lab
#
# IGPO turn-level information-gain rewards (arXiv:2510.14967) for the
# cross-video tool agent, adapted to verl 0.10 V1 trainer + TransferQueue.
#
# For every rollout trajectory with assistant turns 1..A we teacher-force the
# gold answer after each turn prefix and read the mean log-prob of the gold
# tokens under the CURRENT policy (actor compute_log_prob, no grad):
#
#     V_j = mean_logp(gt | prompt + response[:start_of_turn_{j+1}]),  j=0..A-1
#     IG_t = V_t - V_{t-1}                                            t=1..A-1
#
# IG_t is written at the last token of assistant turn t into a sparse
# response-aligned field "igpo_ig_scores"; the "igpo" advantage estimator in
# core_algos.py z-normalizes IG and outcome separately per GRPO group and
# broadcasts gamma-discounted turn returns (paper Sec. 3, gamma=1).
#
# Config is env-var driven (house style of xv_ig_credit_lab):
#   XV_IGPO_ENABLE=1            master switch (also needs adv_estimator=igpo)
#   XV_IGPO_IG_TYPE             log_prob_diff (default) | prob_diff
#   XV_IGPO_TURN_FILTER         all (default) | note_only | compare_only | choose_frames_only
#                               (2026-09-22: tool-specific filters for the "which turn to credit" ablation)
#   XV_IGPO_NOTE_SCALE          multiplier on note-turn IG (default 1.0)
#   XV_IGPO_NOTE_GATE           seen (default) | citation | off
#   XV_IGPO_GATE_SEEN_THR       cited-frames-seen ratio to pass gate (0.8)
#   XV_IGPO_GATE_RANGE          all (default) | endpoints: frames a cited range Fa-Fb contributes
#                               to that ratio (every frame in it, or just Fa and Fb)
#   XV_IGPO_TF_PREFIX           teacher-forcing opener (default "<answer>\n")
#   XV_IGPO_CHUNK               TF sequences per compute_log_prob call (32)
#   XV_IGPO_MAX_TF_LEN          drop TF seqs longer than this (0 = off)

import logging
import os
import re


import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- config


def igpo_enabled() -> bool:
    return os.environ.get("XV_IGPO_ENABLE", "0") == "1"


def _env(name, default):
    return os.environ.get(name, default)


def _envf(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


# ------------------------------------------------------- trajectory parsing

# Ported from xv_ig_credit_lab/replay/extract_events.py (single source of truth
# for the SFT wire format).
CIT_RE = re.compile(r"V(\d+)\s*@\s*F(\d+)(?:\s*[-–~]\s*F?(\d+))?", re.IGNORECASE)
CIT_LONG_RE = re.compile(r"Video\s*(\d+)[^\d]{0,20}?Frame\s*(\d+)(?:\s*[-–~]\s*(\d+))?", re.IGNORECASE)
CHOOSE_RESP_RE = re.compile(r"choose_frames\(video=(\d+), \[(-?\d+), (-?\d+)\]\) returned (\d+) frames.*?: ((?:F\d+(?:, )?)+)", re.DOTALL)
COMPARE_LINE_RE = re.compile(r"^([AB]) = Video (\d+), Frame (\d+):", re.MULTILINE)
INITIAL_RE = re.compile(r"### Video (\d+) — \d+ frames total.*?sample of \d+ frames: ((?:F\d+(?:, )?)+)")
NOTE_CALL_RE = re.compile(r"<tool_call>\s*\{.*?\"name\"\s*:\s*\"note\".*?\}\s*</tool_call>", re.DOTALL)
COMPARE_CALL_RE = re.compile(r"<tool_call>\s*\{.*?\"name\"\s*:\s*\"compare\".*?\}\s*</tool_call>", re.DOTALL)
CHOOSE_CALL_RE = re.compile(r"<tool_call>\s*\{.*?\"name\"\s*:\s*\"choose_frames\".*?\}\s*</tool_call>", re.DOTALL)
NOTE_CONTENT_RE = re.compile(r"\"content\"\s*:\s*\"(.*?)(?<!\\)\"", re.DOTALL)


def parse_citations(content: str):
    cits = []
    for rex in (CIT_RE, CIT_LONG_RE):
        for m in rex.finditer(content):
            cits.append({"video": int(m.group(1)), "start": int(m.group(2)), "end": int(m.group(3) or m.group(2))})
    return cits


def expand_citations(cits, cap: int = 64):
    out = []
    for c in cits:
        lo, hi = min(c["start"], c["end"]), max(c["start"], c["end"])
        if hi - lo > 600:
            continue
        for f in range(lo, hi + 1):
            out.append((c["video"], f))
            if len(out) >= cap * len(cits):
                break
    return out


def citation_endpoints(cits):
    """Like expand_citations, but a range contributes only its two endpoints:
    sampled frames are sparse, so the interior of a range the model did look at
    is mostly frames it was never shown."""
    out = []
    for c in cits:
        lo, hi = min(c["start"], c["end"]), max(c["start"], c["end"])
        if hi - lo > 600:
            continue
        out.append((c["video"], lo))
        if hi != lo:
            out.append((c["video"], hi))
    return out


def _mask_runs(mask_1d):
    """Contiguous runs of 1s in a 1D 0/1 tensor -> list of (start, end) half-open."""
    runs = []
    vals = mask_1d.tolist()
    start = None
    for i, v in enumerate(vals):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(vals)))
    return runs


def _initial_seen_frames(prompt_text: str):
    seen = set()
    for m in INITIAL_RE.finditer(prompt_text):
        vid = int(m.group(1))
        for f in re.findall(r"F(\d+)", m.group(2)):
            seen.add((vid, int(f)))
    return seen


def _tool_frame_refs(tool_text: str):
    refs = []
    m = CHOOSE_RESP_RE.search(tool_text)
    if m:
        vid = int(m.group(1))
        refs.extend((vid, int(f)) for f in re.findall(r"F(\d+)", m.group(5)))
    for _, v, f in COMPARE_LINE_RE.findall(tool_text):
        refs.append((int(v), int(f)))
    return refs


def _analyze_turns(tokenizer, prompt_ids, response_ids, rmask):
    """Segment a trajectory into assistant turns; classify note turns and
    evaluate the grounding gate per turn.

    Returns (runs, turn_info) where runs = [(s, e)] assistant runs and
    turn_info[j] = {"is_note", "gate_ok", "is_compare", "is_choose"} for assistant turn j+1.
    """
    runs = _mask_runs(rmask)
    if not runs:
        return runs, []
    prompt_text = tokenizer.decode(prompt_ids.tolist(), skip_special_tokens=False)
    seen = _initial_seen_frames(prompt_text)
    gate_mode = _env("XV_IGPO_NOTE_GATE", "seen")
    seen_thr = _envf("XV_IGPO_GATE_SEEN_THR", 0.8)
    cited_frames = citation_endpoints if _env("XV_IGPO_GATE_RANGE", "all") == "endpoints" else expand_citations
    resp_list = response_ids.tolist()

    turn_info = []
    for j, (s, e) in enumerate(runs):
        a_text = tokenizer.decode(resp_list[s:e], skip_special_tokens=False)
        is_note = bool(NOTE_CALL_RE.search(a_text))
        gate_ok = True
        if is_note and gate_mode != "off":
            mc = NOTE_CONTENT_RE.search(a_text)
            content = mc.group(1) if mc else a_text
            cits = parse_citations(content)
            if not cits:
                gate_ok = False
            elif gate_mode == "seen":
                cited = cited_frames(cits)
                ratio = (sum(1 for c in cited if c in seen) / len(cited)) if cited else 0.0
                gate_ok = ratio >= seen_thr
        turn_info.append({"is_note": is_note, "gate_ok": gate_ok,
                          "is_compare": bool(COMPARE_CALL_RE.search(a_text)),
                          "is_choose": bool(CHOOSE_CALL_RE.search(a_text))})
        # tool observation between this run and the next updates the seen set
        nxt = runs[j + 1][0] if j + 1 < len(runs) else len(resp_list)
        if e < nxt:
            tool_text = tokenizer.decode(resp_list[e:nxt], skip_special_tokens=False)
            seen.update(_tool_frame_refs(tool_text))
    return runs, turn_info


# ------------------------------------------------------- TF sequence build


def _gt_text(reward_model_row) -> str:
    rm = reward_model_row
    if hasattr(rm, "data"):  # NonTensorData
        rm = rm.data
    if isinstance(rm, dict):
        return str(rm.get("ground_truth", ""))
    return str(rm)


def _wrapper_ids(tokenizer, gt: str):
    """Tokenize '<answer>\\n' + gt jointly; return (ids, gt_start, gt_end)."""
    prefix = _env("XV_IGPO_TF_PREFIX", "<answer>\n")
    full = prefix + gt
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    gs = ge = None
    cut = len(prefix)
    for k, (a, b) in enumerate(offs):
        if b > cut and gs is None:
            gs = k
        if a < len(full):
            ge = k + 1
    if gs is None:  # empty gt
        gs, ge = len(ids), len(ids)
    return ids, gs, ge


def _subset_mm(mm: dict, prefix_ids: torch.Tensor, image_token_id, merge_len: int):
    """Slice pixel_values / image_grid_thw down to the images whose placeholder
    tokens appear in prefix_ids. Returns dict or None on mismatch."""
    if not mm or "image_grid_thw" not in mm:
        return {}
    grid = mm["image_grid_thw"]
    pads_per_img = (grid[:, 0] * grid[:, 1] * grid[:, 2]) // merge_len
    n_pads = int((prefix_ids == image_token_id).sum().item())
    cum = torch.cumsum(pads_per_img, dim=0)
    if n_pads == 0:
        k = 0
    else:
        hit = (cum == n_pads).nonzero()
        if len(hit) == 0:
            return None  # cut point splits an image: should never happen
        k = int(hit[0].item()) + 1
    patch_rows = int((grid[:k, 0] * grid[:k, 1] * grid[:k, 2]).sum().item())
    sub = {
        "pixel_values": mm["pixel_values"][:patch_rows].clone(),
        "image_grid_thw": grid[:k].clone(),
    }
    thw = sub["image_grid_thw"]
    if len(thw):
        sub["images_seqlens"] = torch.repeat_interleave(thw[:, 1] * thw[:, 2], thw[:, 0])
    return sub


def _tf_position_ids(processor, input_ids: torch.Tensor, mm_sub: dict):
    """Replicates AgentLoopWorker._compute_position_ids for an unpadded seq."""
    input_ids = input_ids.unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    if processor is None or not hasattr(processor, "get_rope_index"):
        return torch.arange(input_ids.shape[1], dtype=torch.long)
    from verl.utils.tokenizer.tokenizer import get_processor_token_id

    multi_modal_kwargs = {
        "image_grid_thw": mm_sub.get("image_grid_thw"),
        "video_grid_thw": None,
    }
    get_rope_index_kwargs = getattr(processor, "get_rope_index_kwargs", None)
    if get_rope_index_kwargs is not None:
        multi_modal_kwargs.update(get_rope_index_kwargs(mm_sub))
    # transformers>=5.3 processors want mm_token_type_ids for position ids; the
    # stored mm dict had it popped by the agent loop, so probe adaptively.
    mm_token_type_ids = torch.zeros_like(input_ids)
    image_token_id = get_processor_token_id(processor, "image")
    if image_token_id is not None:
        mm_token_type_ids[0][input_ids[0] == image_token_id] = 1
    try:
        vision_position_ids, _ = processor.get_rope_index(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
            **multi_modal_kwargs,
        )
    except TypeError:
        vision_position_ids, _ = processor.get_rope_index(
            input_ids=input_ids, attention_mask=attention_mask, **multi_modal_kwargs
        )
    vision_position_ids = vision_position_ids.transpose(0, 1)  # (1, 3, L)
    text_position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).view(1, 1, -1)
    return torch.cat((text_position_ids, vision_position_ids), dim=1).squeeze(0)  # (4, L)


# ------------------------------------------------------------- main stage


def compute_igpo_ig_scores(trainer, batch, metrics: dict):
    """Compute per-turn IG under the current policy and return a padded
    (len(batch), max_response_len) float tensor, row-aligned with
    ``batch.keys``, holding sparse IG values at turn-boundary tokens.

    Deliberately NEVER writes to the TransferQueue: adding foreign fields or
    keys to the train partition corrupted the nested per-field storage of the
    real batch (split_with_sizes offset mismatches in update_actor). The
    caller injects the returned tensor into the padded advantage batch
    directly. Returns None-equivalent zeros on failure paths per row."""
    import transfer_queue as tq

    from verl.utils import tensordict_utils as tu
    from verl.utils.tokenizer.tokenizer import get_processor_token_id

    tokenizer, processor = trainer.tokenizer, trainer.processor
    data = tq.kv_batch_get(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["prompts", "responses", "response_mask", "position_ids", "multi_modal_inputs", "reward_model"],
    )
    prompts = list(data["prompts"].unbind())
    responses = list(data["responses"].unbind())
    rmasks = list(data["response_mask"].unbind())
    pos_full = list(data["position_ids"].unbind())
    n = len(prompts)

    image_token_id = get_processor_token_id(processor, "image") if processor else None
    merge_len = 1
    if processor is not None and hasattr(processor, "image_processor"):
        merge_len = int(getattr(processor.image_processor, "merge_size", 1)) ** 2

    ig_type = _env("XV_IGPO_IG_TYPE", "log_prob_diff")
    turn_filter = _env("XV_IGPO_TURN_FILTER", "all")
    note_scale = _envf("XV_IGPO_NOTE_SCALE", 1.0)
    max_tf_len = int(_envf("XV_IGPO_MAX_TF_LEN", 0))
    chunk_target = max(1, int(_envf("XV_IGPO_CHUNK", 32)))

    # ---- 1. build TF entries -------------------------------------------------
    entries = []  # dicts: sample_idx, value_idx, fields...
    per_sample = []  # per sample: {"runs", "turn_info", "n_values"}
    n_mm_fail = n_len_drop = 0
    for i in range(n):
        rmask = rmasks[i]
        runs, turn_info = _analyze_turns(tokenizer, prompts[i], responses[i], rmask)
        info = {"runs": runs, "turn_info": turn_info, "n_values": 0}
        per_sample.append(info)
        if len(runs) < 2:
            continue
        gt = _gt_text(data["reward_model"][i]).strip()
        if not gt:
            continue
        wrap_ids, gs, ge = _wrapper_ids(tokenizer, gt)
        if ge <= gs:
            continue
        mm = data["multi_modal_inputs"][i]
        if hasattr(mm, "data"):
            mm = mm.data
        mm = dict(mm) if mm else {}
        ok = True
        sample_entries = []
        for j in range(len(runs)):  # V_0 .. V_{A-1}
            cut = 0 if j == 0 else runs[j][0]
            prefix = torch.cat([prompts[i], responses[i][:cut]]) if cut else prompts[i]
            mm_sub = _subset_mm(mm, prefix, image_token_id, merge_len)
            if mm_sub is None:
                ok = False
                n_mm_fail += 1
                break
            resp_tf = torch.tensor(wrap_ids, dtype=torch.int64)
            input_ids = torch.cat([prefix, resp_tf])
            if max_tf_len and len(input_ids) > max_tf_len:
                ok = False
                n_len_drop += 1
                break
            # position ids via the prefix invariant (unit-proven): positions of
            # a truncated sequence == prefix slice of the full sequence's
            # positions. The text-only wrapper continues with max+1 increments.
            # ~50x cheaper than re-running get_rope_index per TF sequence.
            plen = len(prefix)
            pfull = pos_full[i]
            prefix_pos = pfull[:, :plen]
            wl = len(resp_tf)
            text_row = torch.arange(plen, plen + wl, dtype=prefix_pos.dtype).view(1, -1)
            vnext = prefix_pos[1:4].amax() + 1 if plen else 0
            vis_rows = (vnext + torch.arange(wl, dtype=prefix_pos.dtype)).view(1, -1).expand(3, -1)
            tf_pos = torch.cat([prefix_pos, torch.cat([text_row, vis_rows], dim=0)], dim=1)
            sample_entries.append(
                {
                    "sample_idx": i,
                    "value_idx": j,
                    "gt_span": (gs, ge),
                    "prompts": prefix,
                    "responses": resp_tf,
                    "input_ids": input_ids,
                    "position_ids": tf_pos,
                    "mm_sub": mm_sub,
                }
            )
        if ok:
            info["n_values"] = len(sample_entries)
            entries.extend(sample_entries)

    ig_rows = [torch.zeros(len(rmasks[i]), dtype=torch.float32) for i in range(n)]

    n_ig_note = n_ig_tool = 0
    ig_note_vals, ig_tool_vals, v0_vals = [], [], []
    gate_blocked = 0

    if entries:
        # ---- 2. chunked teacher-forcing forward -----------------------------
        # The TF batch is dispatched to the actor workers as a plain TensorDict
        # (NOT via TransferQueue: putting foreign-schema keys into the train
        # partition corrupts the per-field nested storage of the real batch —
        # observed as split_with_sizes offset mismatches in update_actor).
        from verl.workers.utils.padding import response_from_nested

        world = trainer.actor_rollout_wg.world_size
        chunk = max(world, (chunk_target // world) * world)
        values = {}  # (sample_idx, value_idx) -> mean logp
        temp = float(trainer.config.actor_rollout_ref.rollout.temperature)

        # one-time guard: sliced positions must match a full get_rope_index
        # recompute; on mismatch fall back to recomputing every TF sequence.
        slice_pos_ok = True
        try:
            ent0 = entries[0]
            ref_pos = _tf_position_ids(processor, ent0["input_ids"], ent0["mm_sub"])
            if not torch.equal(ref_pos.to(ent0["position_ids"].dtype), ent0["position_ids"]):
                slice_pos_ok = False
                logger.warning("IGPO sliced position_ids mismatch vs get_rope_index; using slow recompute path")
        except Exception:
            logger.exception("IGPO position-ids guard check failed; keeping sliced positions")

        for c0 in range(0, len(entries), chunk):
            part = entries[c0 : c0 + chunk]
            real = len(part)
            while len(part) % world:
                part = part + [part[-1]]
            fields = []
            for ent in part:
                input_ids = ent["input_ids"]
                pos = ent["position_ids"] if slice_pos_ok else _tf_position_ids(processor, input_ids, ent["mm_sub"])
                fields.append(
                    {
                        "prompts": ent["prompts"],
                        "responses": ent["responses"],
                        "input_ids": input_ids,
                        "attention_mask": torch.ones_like(input_ids),
                        "response_mask": torch.ones_like(ent["responses"]),
                        "loss_mask": torch.ones_like(ent["responses"]),
                        "position_ids": pos,
                        "multi_modal_inputs": ent["mm_sub"],
                    }
                )
            try:
                td = tu.list_of_dict_to_tensordict(fields)
                # equal-length rows collapse to regular stacked tensors in
                # list_of_dict_to_tensordict; the engine + response_from_nested
                # expect jagged nested layout, so force it. position_ids rows
                # are (4, L) — ragged dim MUST be given explicitly (inference
                # is ambiguous for single/equal-length rows and silently
                # produces offsets over the mrope dim; that exact failure mode
                # corrupts split_with_sizes downstream).
                from verl.utils.tensordict_utils import nested_tensor_from_tensor_list

                for key in ("prompts", "responses", "input_ids", "attention_mask", "response_mask", "loss_mask"):
                    if not td[key].is_nested:
                        td[key] = torch.nested.as_nested_tensor(list(td[key].unbind()), layout=torch.jagged)
                pos_rows = (
                    list(td["position_ids"].unbind())
                    if td["position_ids"].is_nested
                    else list(td["position_ids"].unbind(0))
                )
                td["position_ids"] = nested_tensor_from_tensor_list(pos_rows, ragged_idx=2)
                tu.assign_non_tensor(
                    td, calculate_entropy=False, compute_loss=False, temperature=temp
                )
                out = trainer.actor_rollout_wg.compute_log_prob(td)
                lp = response_from_nested(out["log_probs"], td["response_mask"])
                lp_rows = list(lp.unbind())
                for k, ent in enumerate(part[:real]):
                    gs, ge = ent["gt_span"]
                    row = lp_rows[k]
                    seg = row[gs : min(ge, len(row))]
                    if len(seg) == 0:
                        continue
                    v = seg.float().mean().item()
                    if v != v:  # nan
                        continue
                    values[(ent["sample_idx"], ent["value_idx"])] = v
            except Exception:
                logger.exception("IGPO TF chunk failed; affected turns get zero IG")

        # ---- 3. assemble IG rewards ----------------------------------------
        for i in range(n):
            info = per_sample[i]
            runs, turn_info = info["runs"], info["turn_info"]
            if info["n_values"] < 2:
                continue
            vs = []
            complete = True
            for j in range(info["n_values"]):
                v = values.get((i, j))
                if v is None:
                    complete = False
                    break
                vs.append(v)
            if not complete:
                continue
            v0_vals.append(vs[0])
            if ig_type == "prob_diff":
                import math

                vs = [math.exp(min(v, 0.0)) for v in vs]
            for t in range(1, len(vs)):
                ig = vs[t] - vs[t - 1]
                is_note = turn_info[t - 1]["is_note"] if t - 1 < len(turn_info) else False
                gate_ok = turn_info[t - 1]["gate_ok"] if t - 1 < len(turn_info) else True
                if turn_filter == "note_only" and not is_note:
                    continue
                if turn_filter == "compare_only" and not (t - 1 < len(turn_info) and turn_info[t - 1].get("is_compare")):
                    continue
                if turn_filter == "choose_frames_only" and not (t - 1 < len(turn_info) and turn_info[t - 1].get("is_choose")):
                    continue
                if is_note:
                    if not gate_ok:
                        gate_blocked += 1
                        ig = min(ig, 0.0)  # keep punishment, drop credit
                    ig *= note_scale
                    n_ig_note += 1
                    ig_note_vals.append(ig)
                else:
                    n_ig_tool += 1
                    ig_tool_vals.append(ig)
                if ig == 0.0:
                    ig = 1e-10  # keep boundary detectable downstream
                boundary = runs[t - 1][1] - 1  # last token of assistant turn t
                if 0 <= boundary < len(ig_rows[i]):
                    ig_rows[i][boundary] = ig

    # ---- 4. pack result (no TQ write; caller injects into the adv batch) ----
    max_len = max(len(r) for r in ig_rows) if ig_rows else 1
    padded = torch.zeros(n, max_len)
    for i, r in enumerate(ig_rows):
        padded[i, : len(r)] = r

    all_ig = ig_note_vals + ig_tool_vals
    metrics.update(
        {
            "igpo/n_tf_seqs": float(len(entries)),
            "igpo/n_ig_note": float(n_ig_note),
            "igpo/n_ig_tool": float(n_ig_tool),
            "igpo/gate_blocked": float(gate_blocked),
            "igpo/mm_subset_fail": float(n_mm_fail),
            "igpo/len_dropped": float(n_len_drop),
            "igpo/v0_mean": float(sum(v0_vals) / len(v0_vals)) if v0_vals else 0.0,
            "igpo/ig_mean": float(sum(all_ig) / len(all_ig)) if all_ig else 0.0,
            "igpo/ig_note_mean": float(sum(ig_note_vals) / len(ig_note_vals)) if ig_note_vals else 0.0,
            "igpo/ig_tool_mean": float(sum(ig_tool_vals) / len(ig_tool_vals)) if ig_tool_vals else 0.0,
            "igpo/ig_pos_frac": float(sum(1 for x in all_ig if x > 0) / len(all_ig)) if all_ig else 0.0,
        }
    )
    return padded
