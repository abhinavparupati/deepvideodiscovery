import copy
import json
import os
import re
from typing import Annotated as A
from typing import Literal as L

import dvd.config as config
from dvd.build_database import (clip_search_tool, frame_inspect_tool,
                                global_browse_tool, init_single_video_db)
from dvd.func_call_shema import as_json_schema
from dvd.func_call_shema import doc as D
from dvd.utils import call_openai_model_with_tools, extract_answer, is_placeholder_answer
from concurrent.futures import ThreadPoolExecutor, as_completed

TOPK = 16

class StopException(Exception):
    """
    Stop Execution by raising this exception (Signal that the task is Finished).
    """


def finish(answer: A[str, D("Answer to the user's question.")]) -> None:
    """Call this function after confirming the answer of the user's question, and finish the conversation."""
    raise StopException(answer)


class DVDCoreAgent:
    def __init__(self, video_db_path, video_caption_path, max_iterations):
        self.tools = [frame_inspect_tool, clip_search_tool, global_browse_tool, finish]
        if config.LITE_MODE:
            self.tools.remove(frame_inspect_tool)
        self.name_to_function_map = {tool.__name__: tool for tool in self.tools}
        self.function_schemas = [
            {"function": as_json_schema(func), "type": "function"}
            for func in self.name_to_function_map.values()
        ]
        self.video_db = init_single_video_db(video_caption_path, video_db_path, config.AOAI_EMBEDDING_LARGE_DIM)
        self.video_caption_path = video_caption_path
        self._caption_clips_cache = None
        self.max_iterations = max_iterations
        self.messages = self._construct_messages()

    def _load_caption_clips(self):
        if self._caption_clips_cache is not None:
            return self._caption_clips_cache
        clips = []
        if not self.video_caption_path or not os.path.exists(self.video_caption_path):
            self._caption_clips_cache = clips
            return clips
        try:
            with open(self.video_caption_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            self._caption_clips_cache = clips
            return clips

        for key, value in payload.items():
            if "_" not in key:
                continue
            parts = key.split("_", maxsplit=1)
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            start = int(parts[0])
            end = int(parts[1])
            text = ""
            if isinstance(value, dict):
                text = str(value.get("caption", ""))
            elif isinstance(value, str):
                text = value
            text = re.sub(r"\s+", " ", text).strip()
            text = text.replace("Transcript during this video clip:", "").strip()
            if text:
                clips.append((start, end, text))

        clips.sort(key=lambda x: x[0])
        self._caption_clips_cache = clips
        return clips

    def _is_last_part_question(self, question: str) -> bool:
        q = (question or "").lower()
        patterns = [
            r"\blast\s+part\b",
            r"\bend(ing)?\b",
            r"\bfinal\s+part\b",
            r"\btowards?\s+the\s+end\b",
        ]
        return any(re.search(p, q) for p in patterns)

    def _is_summary_question(self, question: str) -> bool:
        q = (question or "").lower()
        summary_markers = [
            "summarize",
            "summary",
            "key takeaway",
            "main points",
            "what did the speaker talk about",
            "what was discussed",
        ]
        return any(marker in q for marker in summary_markers)

    def _summary_from_transcript_and_tools(self, question: str) -> str | None:
        clips = self._load_caption_clips()
        if not clips:
            return None

        # Sample clips across the full timeline to avoid overfitting to very end snippets.
        total = len(clips)
        stride = max(1, total // 24)
        sampled = [clips[i] for i in range(0, total, stride)][:32]

        lines = []
        for start, end, text in sampled:
            cleaned = re.sub(r"\[\s*__\s*\]", "", text)
            cleaned = cleaned.replace(">>", "")
            cleaned = re.sub(r"\s+", " ", cleaned).strip().strip(".")
            if len(cleaned) < 20:
                continue
            hh_start = f"{start // 3600:02}:{(start % 3600) // 60:02}:{start % 60:02}"
            hh_end = f"{end // 3600:02}:{(end % 3600) // 60:02}:{end % 60:02}"
            lines.append(f"[{hh_start}-{hh_end}] {cleaned}.")

        if not lines:
            return None

        context_blocks = []
        context_blocks.append("Transcript excerpts (across timeline):\n" + "\n".join(lines[:24]))

        # Include tool-derived context for broader semantic grounding.
        try:
            tool_overview = global_browse_tool(self.video_db, "Summarize the major themes discussed in this video")
            context_blocks.append("Global browse context:\n" + str(tool_overview))
        except Exception:
            pass

        for query in [
            "major topics discussed in the video",
            "speaker key arguments and positions",
            "important policy and strategy points",
        ]:
            try:
                searched = clip_search_tool(self.video_db, query, top_k=TOPK)
                context_blocks.append(f"Clip search ({query}):\n{searched}")
            except Exception:
                continue

        summary_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a factual video summarizer. Use only the provided context and transcript excerpts. "
                    "Do not invent details. Prefer concrete topics over abstract language."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Answer the question with a concise grounded summary. "
                    "Return 4-8 bullet points and include approximate timestamps when possible.\n\n"
                    f"Question: {question}\n\n"
                    + "\n\n".join(context_blocks)
                ),
            },
        ]

        response = call_openai_model_with_tools(
            summary_msgs,
            endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
            model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
            tools=[],
            temperature=0.0,
            api_key=config.OPENAI_API_KEY,
        )
        text = extract_answer(response) if response else None
        if text and not is_placeholder_answer(text):
            has_timestamp = bool(re.search(r"\[\d{2}:\d{2}:\d{2}-\d{2}:\d{2}:\d{2}\]", text))
            has_bullets = text.count("-") >= 3 or text.count("\n") >= 3
            # Reject generic prose; keep only grounded summaries with timestamp evidence.
            if has_timestamp and has_bullets:
                return text

        # Deterministic extractive fallback.
        return "Summary from transcript excerpts:\n" + "\n".join(f"- {line}" for line in lines[:8])

    def _answer_from_tail_transcript(self, question: str) -> str | None:
        if not self._is_last_part_question(question):
            return None
        clips = self._load_caption_clips()
        if not clips:
            return None

        min_start = min(start for start, _, _ in clips)
        max_end = max(end for _, end, _ in clips)
        total_span = max(1, max_end - min_start)

        # Interpret "last part" as a trailing window of total duration, not only final lines.
        tail_ratio = float(os.environ.get("DVD_LAST_PART_RATIO", "0.18"))
        min_tail_seconds = int(os.environ.get("DVD_LAST_PART_MIN_SECONDS", "120"))
        max_tail_seconds = int(os.environ.get("DVD_LAST_PART_MAX_SECONDS", "900"))
        tail_window = int(total_span * max(0.05, min(tail_ratio, 0.5)))
        tail_window = max(min_tail_seconds, min(max_tail_seconds, tail_window))
        tail_start = max(min_start, max_end - tail_window)

        tail_clips = [c for c in clips if c[0] >= tail_start]
        if not tail_clips:
            tail_clips = clips[-48:]

        deduped = []
        seen = set()
        for start, end, text in tail_clips:
            norm = text.lower().strip()
            if norm and norm not in seen:
                seen.add(norm)
                deduped.append((start, end, text))

        if not deduped:
            return None

        # Select relevant lines from the trailing window.
        stop_words = {
            "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "what",
            "did", "does", "is", "are", "was", "were", "about", "video", "part", "last", "end",
            "main", "speaker", "talk", "talked", "mention", "mentioned", "this", "that", "it",
        }
        q_tokens = {
            tok for tok in re.findall(r"[a-z0-9']+", (question or "").lower())
            if len(tok) > 2 and tok not in stop_words
        }

        scored = []
        for start, end, text in deduped:
            text_tokens = set(re.findall(r"[a-z0-9']+", text.lower()))
            overlap = len(q_tokens & text_tokens) if q_tokens else 0
            recency = (start - tail_start) / max(1, (max_end - tail_start))
            # Favor relevance first, then recency in the trailing window.
            score = (overlap * 6.0) + recency
            scored.append((score, start, end, text))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:10]
        if not top:
            top = [(0.0, s, e, t) for s, e, t in deduped[-8:]]

        lines = []
        for _, start, end, text in sorted(top, key=lambda x: x[1]):
            hh_start = f"{start // 3600:02}:{(start % 3600) // 60:02}:{start % 60:02}"
            hh_end = f"{end // 3600:02}:{(end % 3600) // 60:02}:{end % 60:02}"
            cleaned = re.sub(r"\[\s*__\s*\]", "", text)
            cleaned = cleaned.replace(">>", "")
            cleaned = re.sub(r"\s+", " ", cleaned).strip().strip(".")
            if len(cleaned) < 24:
                continue
            lines.append(f"[{hh_start}-{hh_end}] {cleaned}.")

        if not lines:
            for _, start, end, text in sorted(scored[-8:], key=lambda x: x[1]):
                hh_start = f"{start // 3600:02}:{(start % 3600) // 60:02}:{start % 60:02}"
                hh_end = f"{end // 3600:02}:{(end % 3600) // 60:02}:{end % 60:02}"
                cleaned = re.sub(r"\[\s*__\s*\]", "", text)
                cleaned = cleaned.replace(">>", "")
                cleaned = re.sub(r"\s+", " ", cleaned).strip().strip(".")
                if cleaned:
                    lines.append(f"[{hh_start}-{hh_end}] {cleaned}.")

        # Produce a concise answer from the selected tail-window lines.
        context = "\n".join(lines[:12])
        summary_msgs = [
            {
                "role": "system",
                "content": "Answer only from provided transcript lines. Do not invent facts.",
            },
            {
                "role": "user",
                "content": (
                    "The following lines are from the last part of the video. "
                    "Give a 1-3 sentence answer to the user's question, grounded only in these lines.\n\n"
                    f"Question: {question}\n\n"
                    f"Transcript lines:\n{context}"
                ),
            },
        ]
        summary_resp = call_openai_model_with_tools(
            summary_msgs,
            endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
            model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
            tools=[],
            temperature=0.0,
            api_key=config.OPENAI_API_KEY,
        )
        summary_text = extract_answer(summary_resp) if summary_resp else None
        if summary_text and not is_placeholder_answer(summary_text):
            return summary_text

        return "In the last part, the transcript includes:\n" + "\n".join(lines[:6])

    def _construct_messages(self):
        messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant who answers multi-step questions by sequentially invoking functions. Follow the THINK → ACT → OBSERVE loop:
  • THOUGHT Reason step-by-step about which function to call next.
  • ACTION   Call exactly one function that moves you closer to the final answer.
  • OBSERVATION Summarize the function's output.
You MUST plan extensively before each function call, and reflect extensively on the outcomes of the previous function calls.
Only pass arguments that come verbatim from the user or from earlier function outputs—never invent them. Continue the loop until the user's query is fully resolved, then end your turn with the final answer. If you are uncertain about code structure or video content, use the available tools to inspect rather than guessing. Plan carefully before each call and reflect on every result. Do not rely solely on blind function calls, as this degrades reasoning quality. Timestamps may be formatted as 'HH:MM:SS' or 'MM:SS'."""
            },
            {
                "role": "user",
                "content": """Carefully read the timestamps and narration in the following script, paying attention to the causal order of events, object details and movements, and people's actions and poses.

Here are tools you can use to reveal your reasoning process whenever the provided information is insufficient.

• To get a global information about events and main subjects in the video, use `global_browse_tool`.
• To search without a specific timestamp, use `clip_search_tool`.
• If the retrieved material lacks precise, question-relevant detail (e.g., an unknown name), call `frame_inspect_tool` with a list of time ranges (list[tuple[HH:MM:SS, HH:MM:SS]]).
• Whenever you are uncertain of an answer after searching, inspect frames in the relevant intervals with `frame_inspect_tool`.
• After locating an answer in the script, always make a **CONFIRM** with `frame_inspect_tool` query.


You can first use `global_browse_tool` to a global information about this video, then invoke multiple times of these tools to prgressively find the answer.

Based on your observations and tool outputs, provide a concise answer that directly addresses the question. \n

Total video length: VIDEO_LENGTH seconds.

Question: QUESTION_PLACEHOLDER"""
            },
        ]
        video_length = self.video_db.get_additional_data()['video_length']
        messages[-1]['content'] = messages[-1]['content'].replace("VIDEO_LENGTH", str(video_length))
        return messages

    def _request_direct_answer(self, msgs: list[dict], question: str) -> dict | None:
        """Fallback path for models that do not reliably emit tool calls."""
        direct_msgs = copy.deepcopy(msgs)
        direct_msgs.append(
            {
                "role": "user",
                "content": (
                    "Tool calling appears unavailable. Provide a direct plain-text answer "
                    "to the question based on the existing observations and context only. "
                    "Do not return JSON, schemas, or function names.\n\n"
                    f"Question: {question}"
                ),
            }
        )
        response = call_openai_model_with_tools(
            direct_msgs,
            endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
            model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
            tools=[],
            temperature=0.0,
            api_key=config.OPENAI_API_KEY,
        )
        if response is None:
            return None
        response.setdefault("role", "assistant")
        return response

    def _grounded_text_fallback(self, question: str) -> dict | None:
        """Fallback that bypasses tool-calling and answers from retrieved context."""
        try:
            context = global_browse_tool(self.video_db, question)
        except Exception:
            context = ""

        fallback_msgs = [
            {
                "role": "system",
                "content": "You are a concise video QA assistant. Answer only from provided context.",
            },
            {
                "role": "user",
                "content": (
                    "Use the context below to answer the question in plain text. "
                    "Do not output JSON, schemas, placeholders, or function names. "
                    "If unsure, say what is known from the context and mention uncertainty briefly.\n\n"
                    f"Question: {question}\n\n"
                    f"Context:\n{context}"
                ),
            },
        ]

        response = call_openai_model_with_tools(
            fallback_msgs,
            endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
            model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
            tools=[],
            temperature=0.0,
            api_key=config.OPENAI_API_KEY,
        )
        if response is None:
            return None
        response.setdefault("role", "assistant")
        return response

    # ------------------------------------------------------------------ #
    # Helper methods
    # ------------------------------------------------------------------ #
    def _append_tool_msg(self, tool_call_id, name, content, msgs):
        msgs.append(
            {
                "tool_call_id": tool_call_id,
                "role": "tool",
                "name": name,
                "content": content,
            }
        )

    def _generalize_question_variants(self, question: str) -> list[str]:
        q = (question or "").strip()
        lowered = q.lower()
        variants = [q]

        if any(token in lowered for token in ["last part", "ending", "towards the end", "final part"]):
            variants.append("what topics are discussed in the final segment of the video")
            variants.append("main points discussed near the end of the video")

        if any(token in lowered for token in ["first part", "beginning", "start of the video"]):
            variants.append("what happens in the beginning segment of the video")

        if "main speaker" in lowered or "speaker" in lowered:
            variants.append("what the speaker talks about in this video")

        deduped = []
        seen = set()
        for item in variants:
            key = item.lower().strip()
            if key and key not in seen:
                seen.add(key)
                deduped.append(item)
        return deduped[:3]

    def _infer_question_style(self, question: str) -> str:
        q = (question or "").lower()
        if self._is_summary_question(question):
            return "summary"
        if self._is_last_part_question(question):
            return "temporal"
        if any(token in q for token in ["compare", "difference", "versus", "vs"]):
            return "comparison"
        if any(token in q for token in ["why", "how", "explain", "reason"]):
            return "explanation"
        return "factoid"

    def _answer_with_reasoned_evidence(self, question: str) -> str | None:
        style = self._infer_question_style(question)
        variants = self._generalize_question_variants(question)
        evidence_blocks = []

        if style == "temporal":
            tail = self._answer_from_tail_transcript(question)
            if tail and not is_placeholder_answer(tail):
                evidence_blocks.append("Temporal evidence:\n" + tail)

        try:
            browse_ctx = global_browse_tool(self.video_db, question)
            evidence_blocks.append("Global context:\n" + str(browse_ctx))
        except Exception:
            pass

        for variant in variants[:3]:
            try:
                hits = clip_search_tool(self.video_db, variant, top_k=TOPK)
                evidence_blocks.append(f"Clip evidence for '{variant}':\n{hits}")
            except Exception:
                continue

        if not evidence_blocks:
            return None

        style_instruction = {
            "summary": "Return 4-8 bullets with concrete topics and timestamps when available.",
            "temporal": "Answer in 1-3 sentences focused on the requested segment with timestamps.",
            "comparison": "Return concise compare/contrast bullets backed by evidence.",
            "explanation": "Return a short explanation with key reasons backed by evidence.",
            "factoid": "Return a concise direct answer in 1-3 sentences backed by evidence.",
        }.get(style, "Return a concise grounded answer.")

        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a video QA agent. Reason from evidence only. "
                    "Do not invent facts. If evidence is weak, say uncertainty briefly."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Answer style: {style}. {style_instruction}\n\n"
                    "Evidence:\n"
                    + "\n\n".join(evidence_blocks)
                ),
            },
        ]

        resp = call_openai_model_with_tools(
            msgs,
            endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
            model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
            tools=[],
            temperature=0.0,
            api_key=config.OPENAI_API_KEY,
        )
        text = extract_answer(resp) if resp else None
        if text and not is_placeholder_answer(text):
            return text
        return None

    def _prefetch_tool_context(self, question: str, msgs: list[dict]) -> None:
        if os.environ.get("DVD_PREFETCH_TOOLS", "true").strip().lower() not in {"1", "true", "yes", "on"}:
            return

        variants = self._generalize_question_variants(question)

        if "global_browse_tool" in self.name_to_function_map:
            try:
                global_result = global_browse_tool(self.video_db, question)
                self._append_tool_msg("prefetch_global", "global_browse_tool", global_result, msgs)
            except Exception as exc:
                self._append_tool_msg(
                    "prefetch_global",
                    "global_browse_tool",
                    f"Prefetch failed: {exc!s}",
                    msgs,
                )

        if "clip_search_tool" in self.name_to_function_map:
            for i, variant in enumerate(variants):
                try:
                    clip_result = clip_search_tool(self.video_db, variant, top_k=TOPK)
                    self._append_tool_msg(f"prefetch_clip_{i}", "clip_search_tool", clip_result, msgs)
                except Exception as exc:
                    self._append_tool_msg(
                        f"prefetch_clip_{i}",
                        "clip_search_tool",
                        f"Prefetch failed: {exc!s}",
                        msgs,
                    )

    def _exec_tool(self, tool_call, msgs):
        name = tool_call["function"]["name"]
        if name not in self.name_to_function_map:
            self._append_tool_msg(tool_call["id"], name, f"Invalid function name: {name!r}", msgs)
            return

        # Parse arguments
        try:
            args = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError as exc:
            raise StopException(f"Error decoding arguments: {exc!s}")

        if "database" in args:
            args["database"] = self.video_db
        
        if "topk" in args:
            if config.OVERWRITE_CLIP_SEARCH_TOPK > 0:
                args["topk"] = config.OVERWRITE_CLIP_SEARCH_TOPK

        # Call the tool
        try:
            print(f"Calling function `{name}` with args: {args}")
            result = self.name_to_function_map[name](**args)
            self._append_tool_msg(tool_call["id"], name, result, msgs)
        except StopException as exc:  # graceful stop
            print(f"Finish task with message: '{exc!s}'")
            raise

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def run(self, question) -> list[dict]:
        """
        Run the ReAct-style loop with OpenAI Function Calling.
        """
        msgs = copy.deepcopy(self.messages)
        msgs[-1]["content"] = msgs[-1]["content"].replace("QUESTION_PLACEHOLDER", question)
        self._prefetch_tool_context(question, msgs)

        for i in range(self.max_iterations):
            # Force a final `finish` on the last iteration to avoid hanging
            if i == self.max_iterations - 1:
                msgs.append(
                    {
                        "role": "user",
                        "content": "Please call the `finish` function to finish the task.",
                    }
                )

            response = call_openai_model_with_tools(
                msgs,
                endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
                model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
                tools=self.function_schemas,
                temperature=0.0,
                api_key=config.OPENAI_API_KEY,
            )
            if response is None:
                return None

            response.setdefault("role", "assistant")
            msgs.append(response)

            # If model does not emit tool calls, try to use plain direct answer text.
            if not (response.get("tool_calls") or []):
                reasoned = self._answer_with_reasoned_evidence(question)
                if reasoned and not is_placeholder_answer(reasoned):
                    msgs.append({"role": "assistant", "content": reasoned, "tool_calls": None})
                    return msgs

                direct = extract_answer(response) if isinstance(response, dict) else None
                if direct and not is_placeholder_answer(direct) and not self._is_last_part_question(question) and not self._is_summary_question(question):
                    return msgs
                if self._is_summary_question(question):
                    summary_answer = self._summary_from_transcript_and_tools(question)
                    if summary_answer and not is_placeholder_answer(summary_answer):
                        msgs.append({"role": "assistant", "content": summary_answer, "tool_calls": None})
                        return msgs
                if self._is_last_part_question(question):
                    tail_answer = self._answer_from_tail_transcript(question)
                    if tail_answer and not is_placeholder_answer(tail_answer):
                        msgs.append({"role": "assistant", "content": tail_answer, "tool_calls": None})
                        return msgs

                # On final iteration, force a plain-text answer fallback.
                if i == self.max_iterations - 1:
                    reasoned = self._answer_with_reasoned_evidence(question)
                    fallback_resp = {"role": "assistant", "content": reasoned, "tool_calls": None} if reasoned else self._request_direct_answer(msgs, question)
                    fallback_text = extract_answer(fallback_resp) if fallback_resp else None
                    if not fallback_text or is_placeholder_answer(fallback_text):
                        fallback_resp = self._grounded_text_fallback(question)
                        fallback_text = extract_answer(fallback_resp) if fallback_resp else None
                    if (not fallback_text or is_placeholder_answer(fallback_text)) and self._is_summary_question(question):
                        summary_answer = self._summary_from_transcript_and_tools(question)
                        if summary_answer and not is_placeholder_answer(summary_answer):
                            fallback_resp = {"role": "assistant", "content": summary_answer, "tool_calls": None}
                            fallback_text = summary_answer
                    if not fallback_text or is_placeholder_answer(fallback_text):
                        tail_answer = self._answer_from_tail_transcript(question)
                        if tail_answer and not is_placeholder_answer(tail_answer):
                            fallback_resp = {"role": "assistant", "content": tail_answer, "tool_calls": None}
                    if fallback_resp is not None:
                        msgs.append(fallback_resp)
                    return msgs

            # Execute any requested tool calls
            try:
                for tool_call in (response.get("tool_calls") or []):
                    self._exec_tool(tool_call, msgs)
            except StopException:
                return msgs

        return msgs

    def parallel_run(self, questions, max_workers=4) -> list[list[dict]]:
        """
        Run multiple questions in parallel.
        """
        results = []
        results = [None] * len(questions)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(self.run, q): idx
                for idx, q in enumerate(questions)
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    print(f"Error processing question: {e}")
                    results[idx] = None
        return results

    # ------------------------------------------------------------------ #
    # Streaming (generator) loop
    # ------------------------------------------------------------------ #
    def stream_run(self, question):
        """
        A generator version of `run`.  
        Yields:
            dict: every assistant / tool message produced during reasoning.
        """
        msgs = copy.deepcopy(self.messages)
        msgs[-1]["content"] = msgs[-1]["content"].replace("QUESTION_PLACEHOLDER", question)
        self._prefetch_tool_context(question, msgs)

        for i in range(self.max_iterations):
            # Force a final `finish` on the last iteration
            if i == self.max_iterations - 1:
                final_usr_msg = {
                    "role": "user",
                    "content": "Please call the `finish` function to finish the task.",
                }
                msgs.append(final_usr_msg)
                # Don't yield user messages to the UI

            response = call_openai_model_with_tools(
                msgs,
                endpoints=config.AOAI_ORCHESTRATOR_LLM_ENDPOINT_LIST,
                model_name=config.AOAI_ORCHESTRATOR_LLM_MODEL_NAME,
                tools=self.function_schemas,
                temperature=0.0,
                api_key=config.OPENAI_API_KEY,
            )
            if response is None:
                return

            response.setdefault("role", "assistant")
            msgs.append(response)
            yield response  # ← stream assistant reply

            # Execute any requested tool calls
            try:
                for tool_call in (response.get("tool_calls") or []):
                    # Yield a formatted message about the tool being called
                    tool_name = tool_call.get("function", {}).get("name", "unknown")
                    tool_args = tool_call.get("function", {}).get("arguments", "{}")
                    yield {
                        "role": "tool_call",
                        "name": tool_name,
                        "arguments": tool_args
                    }
                    
                    self._exec_tool(tool_call, msgs)
                    # Only yield the tool result message
                    if msgs[-1].get("role") == "tool":
                        yield msgs[-1]  # ← stream tool observation
            except StopException:
                return


def single_run_wrapper(info) -> dict:
    qid, video_db_path, video_caption_path, question = info
    agent = DVDCoreAgent(video_db_path, video_caption_path, question)
    msgs = agent.run()
    return {qid: msgs}


def main():
    video_caption_path = "./video_database/i2qSxMVeVLI/captions/captions.json"
    video_db_path = "./video_database/i2qSxMVeVLI/database.json"
    question = """What color are the lights on the coaches' chairs when they turn around?
(A) Red
(B) White
(C) Black
(D) Yellow"""
    
    agent = DVDCoreAgent(video_db_path, video_caption_path, max_iterations=15)
    messages = agent.run(question)

    if messages:
        for m in messages:
            import pdb; pdb.set_trace()
            if m.get('role') == 'assistant':
                print(m)


if __name__ == "__main__":
    main()
