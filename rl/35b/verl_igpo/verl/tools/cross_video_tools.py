# Copyright 2026 Cross-Video Tool Agent
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cross-Video tools for multi-video tool-agent RL training.

Ports the three-tool environment from
``cross-video/xv_traj_gen/xv_env.py`` (the SFT trajectory-generation env)
into verl's ``BaseTool`` interface:

- ``choose_frames``: inspect one video interval, return up to N uniformly
  sampled frames.
- ``compare``: inspect two intervals (typically from two videos), frames
  interleaved in temporal order A,B,A,B,...
- ``note``: append an entry to a persistent notebook; the full notebook is
  echoed back after every write.

Frames are pre-extracted at 1 fps with a burned-in "Video N / Frame M"
watermark and named ``f_%06d.jpg`` with 1-based frame numbers.

Success/error message formats are kept byte-identical to ``xv_env.py`` so RL
rollouts match the SFT trajectory distribution.

Tool state
----------
The three tools share per-trajectory state (per-tool call budgets and the
notebook). The latest verl ToolAgentLoop calls ``create()``/``release()``
around every single tool call, so instances are ephemeral; the shared state
therefore lives in ``agent_data.extra_fields["xv_state"]`` (``AgentData`` is
per-trajectory and passed to ``execute`` as a kwarg).

Dataset ``tools_kwargs`` format (same dict for all three tools)::

    {
      "choose_frames": {"create_kwargs": {"videos": [
          {"idx": 1, "frames_dir": "/abs/path", "n_frames": 278}, ...]}},
      "compare":       {"create_kwargs": {...same...}},
      "note":          {"create_kwargs": {...same...}}
    }

The returned ``ToolResponse.text`` contains literal ``<image>`` placeholders
at the positions where the returned frames belong (identical to the SFT wire
format). ``XVToolAgentLoop`` splits the text on the placeholders and builds an
interleaved multimodal tool message. Plain ``ToolAgentLoop`` would instead
put all images before the text, which does NOT match the SFT format — use
``XVToolAgentLoop`` (agent_name ``xv_tool_agent``) for training.
"""

import logging
import math
import os
from typing import Any, Optional
from uuid import uuid4

import numpy as np
from PIL import Image

from .base_tool import BaseTool
from .schemas import OpenAIFunctionToolSchema, ToolResponse

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

XV_STATE_KEY = "xv_state"
XV_TOOL_ORDER = ("choose_frames", "compare", "note")

# Defaults mirror cross-video/xv_traj_gen/xv_config.py
DEFAULT_MAX_CALLS_PER_TOOL = 5
DEFAULT_CHOOSE_MAX_FRAMES = 8
DEFAULT_COMPARE_MAX_PER_SIDE = 8
DEFAULT_FRAME_FILENAME_TEMPLATE = "f_{:06d}.jpg"
# Matches SFT sizing: ms-swift IMAGE_MAX_TOKEN_NUM=64 => 64 * (16*2)^2 px.
DEFAULT_MAX_PIXELS = 65536
DEFAULT_MIN_PIXELS = 4096
IMAGE_FACTOR = 32


def uniform_sample(n_total: int, n_samples: int, start: int = 1) -> list[int]:
    """Uniformly pick ``n_samples`` 1-based frame numbers from [start, start+n_total-1].

    Byte-identical port of ``xv_traj_gen/xv_utils.uniform_sample``.
    """
    if n_total <= 0:
        return []
    if n_total <= n_samples:
        return list(range(start, start + n_total))
    idx = np.linspace(0, n_total - 1, n_samples)
    return sorted({start + int(round(i)) for i in idx})


def waterfill_allocation(frame_counts: list[int], total_budget: int) -> list[int]:
    """Water-filling allocation of a total frame budget across videos.

    Byte-identical port of ``xv_traj_gen/xv_utils.waterfill_allocation``.
    """
    n = len(frame_counts)
    alloc = [0] * n
    remaining = total_budget
    active = [i for i in range(n) if frame_counts[i] > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        progressed = False
        for i in list(active):
            take = min(share, frame_counts[i] - alloc[i], remaining)
            if take > 0:
                alloc[i] += take
                remaining -= take
                progressed = True
            if alloc[i] >= frame_counts[i]:
                active.remove(i)
            if remaining <= 0:
                break
        if not progressed:
            break
    return alloc


def smart_resize(
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """Qwen-style smart resize: dims divisible by ``factor``, area in [min, max]."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class _FallbackAgentData:
    """Minimal stand-in for AgentData when tools are used outside the agent loop (tests)."""

    def __init__(self):
        self.extra_fields: dict[str, Any] = {}


class CrossVideoBaseTool(BaseTool):
    """Shared budget/state logic for the three cross-video tools."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}
        self.max_calls_per_tool = int(config.get("max_calls_per_tool", DEFAULT_MAX_CALLS_PER_TOOL))
        self.frame_filename_template = config.get("frame_filename_template", DEFAULT_FRAME_FILENAME_TEMPLATE)
        self.max_pixels = int(config.get("max_pixels", DEFAULT_MAX_PIXELS))
        self.min_pixels = int(config.get("min_pixels", DEFAULT_MIN_PIXELS))

    # ── lifecycle ──
    async def create(self, instance_id: Optional[str] = None, **kwargs) -> tuple[str, ToolResponse]:
        if instance_id is None:
            instance_id = str(uuid4())
        create_kwargs = kwargs.get("create_kwargs", None)
        if create_kwargs is None or (isinstance(create_kwargs, dict) and not create_kwargs):
            create_kwargs = kwargs
        videos_meta = create_kwargs.get("videos", None)
        if videos_meta is None:
            videos_meta = []
        # tools_kwargs may arrive as numpy object arrays after DataProto collation
        videos_meta = list(videos_meta)
        videos: dict[int, dict[str, Any]] = {}
        for v in videos_meta:
            videos[int(v["idx"])] = {
                "idx": int(v["idx"]),
                "frames_dir": str(v["frames_dir"]),
                "n_frames": int(v["n_frames"]),
            }
        self._instance_dict[instance_id] = {"videos": videos}
        return instance_id, ToolResponse()

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)

    # ── shared per-trajectory state ──
    @staticmethod
    def _get_state(agent_data: Any) -> dict[str, Any]:
        if agent_data is None or not hasattr(agent_data, "extra_fields"):
            agent_data = _FallbackAgentData()
        state = agent_data.extra_fields.get(XV_STATE_KEY)
        if state is None:
            state = {
                "calls": {t: 0 for t in XV_TOOL_ORDER},
                "notebook": [],
                "tools_used": [],
            }
            agent_data.extra_fields[XV_STATE_KEY] = state
        return state

    def _budget_error(self, state: dict[str, Any]) -> Optional[str]:
        """Return the xv_env-format budget error text, or None if within budget."""
        if state["calls"][self.name] < self.max_calls_per_tool:
            return None
        others = [t for t in XV_TOOL_ORDER if state["calls"][t] < self.max_calls_per_tool]
        hint = f"Remaining tools: {', '.join(others)}." if others else "All budgets exhausted — provide your answer."
        return f"Error: You have already used all {self.max_calls_per_tool} {self.name} calls. {hint}"

    # ── frame IO ──
    def _frame_path(self, videos: dict[int, dict[str, Any]], vidx: int, frame_no: int) -> str:
        return os.path.join(videos[vidx]["frames_dir"], self.frame_filename_template.format(frame_no))

    def _load_frame(self, path: str) -> Optional[Image.Image]:
        try:
            img = Image.open(path)
            img = img.convert("RGB")
        except Exception as e:  # missing/corrupt file: infra error, not the model's fault
            logger.warning("cross_video tool failed to load frame %s: %s", path, e)
            return None
        w, h = img.size
        h_bar, w_bar = smart_resize(h, w, min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        if (w_bar, h_bar) != (w, h):
            img = img.resize((w_bar, h_bar), resample=Image.Resampling.BICUBIC)
        return img

    def _load_frames(
        self, videos: dict[int, dict[str, Any]], frame_refs: list[tuple[int, int]]
    ) -> tuple[list[Image.Image], Optional[str]]:
        """Load (vidx, frame_no) refs. Returns (images, error). All-or-nothing."""
        images = []
        for vidx, frame_no in frame_refs:
            img = self._load_frame(self._frame_path(videos, vidx, frame_no))
            if img is None:
                return [], (
                    f"Error: frame file missing for Video {vidx}, Frame {frame_no}. "
                    f"Try a different interval."
                )
            images.append(img)
        return images, None

    # ── execute wrapper: budget + arg validation, xv_env semantics ──
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        state = self._get_state(agent_data)
        budget_err = self._budget_error(state)
        if budget_err is not None:
            return ToolResponse(text=budget_err), 0.0, {"success": False, "error": "budget_exhausted"}

        instance = self._instance_dict.get(instance_id, {})
        videos = instance.get("videos", {})
        try:
            return self._run(state, videos, parameters or {})
        except (TypeError, ValueError) as e:
            return (
                ToolResponse(text=f"Error: invalid arguments for {self.name}: {e}"),
                0.0,
                {"success": False, "error": "invalid_arguments"},
            )

    def _run(
        self, state: dict[str, Any], videos: dict[int, dict[str, Any]], args: dict[str, Any]
    ) -> tuple[ToolResponse, float, dict]:
        raise NotImplementedError

    def _consume(self, state: dict[str, Any]) -> None:
        state["calls"][self.name] += 1
        state["tools_used"].append(self.name)


class CrossVideoChooseFramesTool(CrossVideoBaseTool):
    """choose_frames: inspect one interval of one video (<= N uniformly sampled frames)."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.max_frames = int(config.get("max_frames", DEFAULT_CHOOSE_MAX_FRAMES))

    def _run(self, state, videos, args):
        vidx = int(args.get("video_index", args.get("video", 0)))
        start = int(args.get("start_frame", args.get("start", 0)))
        end = int(args.get("end_frame", args.get("end", 0)))
        if vidx not in videos:
            return (
                ToolResponse(text=f"Error: video_index {vidx} does not exist. Valid videos: 1..{len(videos)}."),
                0.0,
                {"success": False, "error": "bad_video_index"},
            )
        n = videos[vidx]["n_frames"]
        if start > end:
            start, end = end, start
        if start < 1 or end > n:
            return (
                ToolResponse(
                    text=f"Error: interval [{start}, {end}] out of range — Video {vidx} has frames 1..{n}."
                ),
                0.0,
                {"success": False, "error": "out_of_range"},
            )
        frames = uniform_sample(end - start + 1, self.max_frames, start=start)
        images, load_err = self._load_frames(videos, [(vidx, f) for f in frames])
        if load_err is not None:
            return ToolResponse(text=load_err), 0.0, {"success": False, "error": "frame_missing"}
        self._consume(state)
        subsampled = (
            f" (interval wider than {self.max_frames} frames, uniformly subsampled)"
            if end - start + 1 > len(frames)
            else ""
        )
        text = (
            f"choose_frames(video={vidx}, [{start}, {end}]) returned {len(frames)} frames"
            f"{subsampled}: {', '.join('F' + str(f) for f in frames)}\n"
            + "<image>" * len(frames)
        )
        return (
            ToolResponse(text=text, image=images),
            0.0,
            {"success": True, "num_frames": len(frames), "video": vidx, "frames": frames},
        )


class CrossVideoCompareTool(CrossVideoBaseTool):
    """compare: two segments side by side, frames interleaved in temporal order A,B,A,B,..."""

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema):
        super().__init__(config, tool_schema)
        self.max_per_side = int(config.get("max_per_side", DEFAULT_COMPARE_MAX_PER_SIDE))

    def _run(self, state, videos, args):
        try:
            va, sa, ea = int(args["video_a"]), int(args["start_a"]), int(args["end_a"])
            vb, sb, eb = int(args["video_b"]), int(args["start_b"]), int(args["end_b"])
        except KeyError as e:
            return (
                ToolResponse(
                    text=f"Error: compare requires video_a/start_a/end_a/video_b/start_b/end_b (missing {e})."
                ),
                0.0,
                {"success": False, "error": "missing_params"},
            )
        for v, s, e_, tag in ((va, sa, ea, "A"), (vb, sb, eb, "B")):
            if v not in videos:
                return (
                    ToolResponse(
                        text=f"Error: segment {tag} refers to video {v}, which does not exist "
                        f"(valid: 1..{len(videos)})."
                    ),
                    0.0,
                    {"success": False, "error": "bad_video_index"},
                )
            n = videos[v]["n_frames"]
            if min(s, e_) < 1 or max(s, e_) > n:
                return (
                    ToolResponse(
                        text=f"Error: segment {tag} interval [{s}, {e_}] out of range — "
                        f"Video {v} has frames 1..{n}."
                    ),
                    0.0,
                    {"success": False, "error": "out_of_range"},
                )
        if sa > ea:
            sa, ea = ea, sa
        if sb > eb:
            sb, eb = eb, sb
        fa = uniform_sample(ea - sa + 1, self.max_per_side, start=sa)
        fb = uniform_sample(eb - sb + 1, self.max_per_side, start=sb)
        # Positional interleave: A1 B1 A2 B2 ... (temporal alignment)
        seq: list[tuple[str, int, int]] = []
        for i in range(max(len(fa), len(fb))):
            if i < len(fa):
                seq.append(("A", va, fa[i]))
            if i < len(fb):
                seq.append(("B", vb, fb[i]))
        images, load_err = self._load_frames(videos, [(v, f) for _, v, f in seq])
        if load_err is not None:
            return ToolResponse(text=load_err), 0.0, {"success": False, "error": "frame_missing"}
        self._consume(state)
        listing = "\n".join(f"{tag} = Video {v}, Frame {f}: <image>" for tag, v, f in seq)
        text = (
            f"compare(A = Video {va} [{sa}, {ea}], B = Video {vb} [{sb}, {eb}]) — "
            f"{len(fa)}+{len(fb)} frames interleaved in temporal order:\n{listing}"
        )
        return (
            ToolResponse(text=text, image=images),
            0.0,
            {"success": True, "num_frames": len(seq), "video_a": va, "video_b": vb},
        )


class CrossVideoNoteTool(CrossVideoBaseTool):
    """note: append one entry to the persistent notebook, echo the full notebook back."""

    def _run(self, state, videos, args):
        content = str(args.get("content", "")).strip()
        if not content:
            return (
                ToolResponse(text="Error: note requires a non-empty 'content'."),
                0.0,
                {"success": False, "error": "empty_content"},
            )
        self._consume(state)
        state["notebook"].append(content)
        notebook = state["notebook"]
        notebook_text = "\n".join(f"{i}. {t}" for i, t in enumerate(notebook, 1)) if notebook else "(empty)"
        text = f"Note saved. Current notebook ({len(notebook)} entries):\n{notebook_text}"
        return ToolResponse(text=text), 0.0, {"success": True, "n_entries": len(notebook)}
