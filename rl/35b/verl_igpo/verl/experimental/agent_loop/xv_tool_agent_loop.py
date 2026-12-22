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
"""Cross-Video tool agent loop.

Subclass of :class:`ToolAgentLoop` with two changes needed to keep RL rollouts
token-identical to the cross-video SFT trajectory format
(``cross-video/xv_traj_gen``):

1. ``tools`` are NEVER passed to the chat template. The SFT system prompt
   already embeds the three tool JSON schemas as literal text inside
   ``<tools></tools>`` tags, and the Qwen3.5 checkpoint's chat template would
   otherwise inject a second, conflicting XML-style tool section
   (``<function=...><parameter=...>``) that contradicts the JSON
   ``{"name": ..., "arguments": ...}`` format the SFT model learned.

2. Tool response messages interleave text and images following the literal
   ``<image>`` placeholders in ``ToolResponse.text`` (e.g. compare returns
   ``A = Video 1, Frame 12: <image>\nB = Video 2, Frame 40: <image> ...``).
   The stock ToolAgentLoop puts all images BEFORE the text, which does not
   match the SFT wire format.

Register via ``actor_rollout_ref.rollout.agent.agent_loop_config_path`` and
select with dataset column ``agent_name = "xv_tool_agent"`` (or
``agent.default_agent_loop=xv_tool_agent``).
"""

import asyncio
import logging
import os
from typing import Any, Optional

from verl.experimental.agent_loop.agent_loop import register
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.utils.profiler import simple_timer

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

IMAGE_PLACEHOLDER = "<image>"


def build_interleaved_content(text: str, images: list[Any]) -> str | list[dict[str, Any]]:
    """Build tool-message content interleaving text segments and images.

    ``text`` contains one literal ``<image>`` placeholder per image, marking
    where each frame belongs. When the placeholder count does not match the
    image count (e.g. after tool-response truncation), fall back to all images
    first followed by the cleaned text, and log a warning.
    """
    if not images:
        return text or ""
    parts = (text or "").split(IMAGE_PLACEHOLDER)
    content: list[dict[str, Any]] = []
    if len(parts) == len(images) + 1:
        for i, part in enumerate(parts):
            if part:
                content.append({"type": "text", "text": part})
            if i < len(images):
                content.append({"type": "image", "image": images[i]})
        return content
    logger.warning(
        "xv_tool_agent: %d <image> placeholders but %d images; falling back to images-then-text.",
        max(0, len(parts) - 1),
        len(images),
    )
    for img in images:
        if img is not None:
            content.append({"type": "image", "image": img})
    cleaned = (text or "").replace(IMAGE_PLACEHOLDER, "")
    if cleaned:
        content.append({"type": "text", "text": cleaned})
    return content


@register("xv_tool_agent")
class XVToolAgentLoop(ToolAgentLoop):
    """ToolAgentLoop with SFT-faithful chat-template usage and tool messages."""

    # Per-worker cap on in-flight trajectories. Every turn resubmits the FULL
    # accumulated multimodal context, and the sglang scheduler retains ~150MB
    # host RAM per queued/cached request; unbounded fire-and-forget submission
    # (verl's default) OOM-killed 2TB-RAM hosts at bs64*n8. Class-level so all
    # trajectories in one AgentLoopWorker process share the limit.
    _xv_semaphore: Optional[asyncio.Semaphore] = None

    @classmethod
    def _get_xv_semaphore(cls) -> asyncio.Semaphore:
        if cls._xv_semaphore is None:
            cls._xv_semaphore = asyncio.Semaphore(int(os.getenv("XV_MAX_CONCURRENT", "6")))
        return cls._xv_semaphore

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        async with self._get_xv_semaphore():
            return await super().run(sampling_params, **kwargs)

    # ── 1. never pass tool schemas to the chat template ──
    async def ct_build_initial_tokens(self, messages, tools=None, **kwargs):
        return await super().ct_build_initial_tokens(messages, tools=None, **kwargs)

    async def ct_merge_non_assistant_msg(
        self,
        previous_messages,
        updated_messages,
        runtime_token_ids,
        response_mask,
        response_logprobs=None,
        tools=None,
    ):
        return await super().ct_merge_non_assistant_msg(
            previous_messages,
            updated_messages,
            runtime_token_ids,
            response_mask,
            response_logprobs,
            tools=None,
        )

    # ── 2. interleaved tool messages (adapted from ToolAgentLoop) ──
    async def _handle_processing_tools_state(self, agent_data: AgentData) -> AgentState:
        """Execute tool calls and append tool messages with interleaved text/images."""
        add_messages: list[dict[str, Any]] = []
        new_images_this_turn: list[Any] = []
        previous_messages = list(agent_data.messages)

        tasks = []
        for tool_call in agent_data.tool_calls[: self.max_parallel_calls]:
            tasks.append(self._call_tool(tool_call, agent_data.tools_kwargs, agent_data))

        with simple_timer("tool_calls", agent_data.metrics):
            responses = await asyncio.gather(*tasks)

        for tool_index, (tool_response, tool_reward, _) in enumerate(responses):
            tool_call = agent_data.tool_calls[tool_index]
            images = [img for img in (tool_response.image or []) if img is not None]
            if images and not getattr(self.processor, "image_processor", None):
                raise ValueError(
                    "Multimedia data can only be processed by `processor`, but the processor is None. "
                    "Use a VLM as the base model for cross-video tools."
                )
            if tool_response.video:
                raise NotImplementedError("Cross-video tools return images only; got video content.")

            message = {"role": "tool", "content": build_interleaved_content(tool_response.text, images)}
            if tool_call.tool_call_id is not None:
                message["tool_call_id"] = tool_call.tool_call_id
            add_messages.append(message)
            new_images_this_turn.extend(images)

            if tool_reward is not None:
                agent_data.tool_rewards.append(tool_reward)

        self._assert_mm_supported(bool(new_images_this_turn))

        agent_data.messages.extend(add_messages)

        merge_result, response_mask, response_logprobs = await self.ct_merge_non_assistant_msg(
            previous_messages,
            agent_data.messages,
            agent_data.prompt_ids,
            agent_data.response_mask,
            agent_data.response_logprobs if agent_data.response_logprobs else None,
            tools=None,
        )
        if len(response_mask) >= self.response_length:
            return AgentState.TERMINATED
        agent_data.prompt_ids = merge_result.token_ids
        agent_data.response_mask = response_mask
        if agent_data.response_logprobs:
            agent_data.response_logprobs = response_logprobs or []

        # Keep original image objects, in placeholder order, for rollout and
        # final multimodal postprocessing.
        if new_images_this_turn:
            if agent_data.image_data is None:
                agent_data.image_data = []
            elif not isinstance(agent_data.image_data, list):
                agent_data.image_data = [agent_data.image_data]
            agent_data.image_data.extend(new_images_this_turn)

        agent_data.user_turns += 1
        return AgentState.GENERATING
