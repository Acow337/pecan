import json
import copy
from typing import Any, List, Dict, Tuple
from collections import defaultdict
from uuid import uuid4
import traceback
from skyrl_agent.functional.utils import (
    Transition,
    record_transition,
    StepResult,
    StepException,
    ContextWindowExceeded,
    ParseError,
    NoToolCall,
    ToolExecutionFailed,
)


from skyrl_agent.functional.history import (
    MessageHistory,
    MessageEncoder,
    parse_tool_call,
    extract_tool_info,
    check_truncated_tool_call,
    format_output_preview,
)
from skyrl_agent.config.configuration_utils import TrajectoryConfig
from skyrl_agent.integrations.base import AsyncInferBackend
from skyrl_agent.tools.base import TOOL_REGISTRY
from skyrl_agent.dispatcher.async_utils import call_sync_from_async
from .messages import (
    TOOL_CALL_PARSE_ERROR_GUIDANCE,
    NO_TOOL_CALL_DETECTED_GUIDANCE,
    TOOL_INVOCATION_ERROR_GUIDANCE,
    get_turn_reminder_text,
)
from skyrl_agent.functional.function_calling import convert_fncall_messages_to_non_fncall_messages

continue_even_exception = True

from loguru import logger

logger.add("record.log", level="INFO")

function_call_format = """
<function=example_function_name>
<parameter=example_parameter_1>value_1</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
"""

# TODO verify the answer
# TODO 

import asyncio
import random
import aiohttp

RETRY_EXCEPTIONS = (
    aiohttp.client_exceptions.ServerDisconnectedError,
    aiohttp.client_exceptions.ClientConnectionError,
    asyncio.TimeoutError,
)

async def retry_async(func, *, attempts=5, base_delay=0.5, max_delay=8.0):
    last_exc = None
    for i in range(attempts):
        try:
            return await func()
        except RETRY_EXCEPTIONS as e:
            last_exc = e
            if i == attempts - 1:
                raise
            # 指数退避 + 抖动
            delay = min(max_delay, base_delay * (2 ** i))
            delay = delay * (0.5 + random.random())  # jitter
            await asyncio.sleep(delay)
    raise last_exc  # 理论上不会走到这


class MemoryAnswerAgent:
    def __init__(
        self,
        traj_config: TrajectoryConfig,
        infer_engine: AsyncInferBackend,
        tokenizer: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.infer_engine = infer_engine
        self.sampling_params = traj_config.sampling_params

        self.max_prompt_length = traj_config.max_prompt_length
        self.qwen3_enable_thinking = traj_config.qwen3_enable_thinking
        self.qwen3_acc_thinking = traj_config.qwen3_acc_thinking

        self.instance_id = traj_config.instance_id
        self.trajectory_id = traj_config.trajectory_id
        self.max_iterations = traj_config.max_iterations
        self.early_step_threshold = traj_config.early_step_threshold
        self.enable_turn_reminder = getattr(traj_config, "enable_turn_reminder", False)

        self.step_count = 0
        self.history = MessageHistory()
        self.tools = {}
        self.tool_params = []
        self.transitions: List[Transition] = []  # Record transitions per LLM call

        self.agent_id = uuid4().hex
        print("=======register tools=========")
        print(traj_config.tools)
        self._register_tools(traj_config.tools)

        # Message encoder
        self.message_encoder = MessageEncoder(
            tokenizer, qwen3_enable_thinking=self.qwen3_enable_thinking, qwen3_acc_thinking=self.qwen3_acc_thinking
        )

        self.prompt_token_len = 0
        self.response_token_len = 0

        # Debug and profiling flags/counters
        self._debug = bool(traj_config.debug_log)
        self._profile_enabled = bool(traj_config.profile_tools)
        self._tool_calls_total: int = 0
        self._tool_calls_by_name: Dict[str, int] = defaultdict(int)

    def _register_tools(self, tools: List[str]) -> None:
        """Register a list of tool instances."""
        print(f"[Register Tools] {tools}")
        for name in tools:
            if name not in TOOL_REGISTRY:
                raise ValueError(f"Unknown tool '{name}'. Must be one of: {list(TOOL_REGISTRY)}")
            tool = TOOL_REGISTRY[name]()
            # Enforce unique function names per agent for ALL tools
            if tool.name in self.tools:
                raise ValueError(
                    f"Duplicate tool function name '{tool.name}' for this agent. "
                    f"Tool function names must be unique per agent."
                )
            self.tools[tool.name] = tool
            self.tool_params.append(tool.get_tool_param())
            print(f"_register_tools success: {tool.name}")

    @record_transition
    async def _generate_with_recording(self, prompts, sampling_params, request_id):
        """LLM generation wrapper that records transitions.

        This method is decorated to automatically capture:
        - input_ids: tokens fed to the LLM
        - output_tokens: tokens generated by the LLM
        - logprobs: log probabilities of generated tokens
        """
        return await self.infer_engine.async_generate_prompts(
            prompts=prompts,
            sampling_params=sampling_params,
            request_id=request_id,
        )
    


    def _prepare_llm_input(self) -> Tuple[str, Dict]:
        """Prepare prompt string and sampling params for LLM (no tokenization).

        Returns:
            Tuple of (prompt_str, sampling_params)
        """

        # Check if history was reset - store flag before clearing it
        history_was_reset = self.history.was_reset()
        if history_was_reset:
            # token相关不再使用，但保留字段以免其它地方依赖
            self.prompt_token_len = 0
            self.history.clear_reset_flag()

        # Add turn reminder to history (optional via config)
        if self.enable_turn_reminder:
            remaining_steps = self.max_iterations - self.step_count + 1
            reminder_text = get_turn_reminder_text(
                self.step_count,
                remaining_steps,
                early_step_threshold=self.early_step_threshold,
            )
            self.history.add_turn_reminder(reminder_text)
        
        prompt_str = convert_fncall_messages_to_non_fncall_messages(self.history.messages,self.tool_params)
        # print("=====prompt_str=====")
        # print(prompt_str)

        # 不再能精确计算token长度；这里保留字段但置0/不更新
        # self.response_token_len = 0
        # Prepare sampling params（max_tokens 无法基于token精确扣减；按原值/配置返回即可）
        sampling_params = copy.deepcopy(self.sampling_params)
        # 如果你仍想保留这行，会因为response_token_len=0而退化为max_prompt_length
        sampling_params["max_tokens"] = self.max_prompt_length - self.response_token_len

        return prompt_str, sampling_params
    

    def _prepare_llm_input_deprecated(self) -> tuple[List[int], Dict]:
        """[DEPRECATED] Prepare input_ids and sampling params for LLM.

        This is an old version that performs retokenization at every turn.
        This method is deprecated and will be removed in a future version.
        Use `_prepare_llm_input()` instead.

        Returns:
            Tuple of (input_ids, sampling_params)
        """

        # Check if history was reset - store flag before clearing it
        history_was_reset = self.history.was_reset()
        if history_was_reset:
            self.prompt_token_len = 0
            self.history.clear_reset_flag()

        # Track token lengths
        # Encode messages to input_ids
        if self.enable_turn_reminder:
            remaining_steps = self.max_iterations - self.step_count + 1
            reminder_text = get_turn_reminder_text(
                self.step_count,
                remaining_steps,
                early_step_threshold=self.early_step_threshold,
            )
            self.history.add_turn_reminder(reminder_text)

        input_ids = self.message_encoder.encode_messages(
            self.history.messages,
            self.tool_params,
            is_first_message=True,
        )
        # Set prompt_token_len on first message (initial setup) or after history reset
        is_prompt = len(self.history) == 2  # system + user (possibly with reminder appended)
        if is_prompt or history_was_reset:
            self.prompt_token_len = len(input_ids)

        self.response_token_len = len(input_ids) - self.prompt_token_len

        # Prepare sampling params
        sampling_params = copy.deepcopy(self.sampling_params)
        sampling_params["max_tokens"] = self.max_prompt_length - self.response_token_len

        return input_ids, sampling_params

    def _handle_parse_error(self, error: str) -> None:
        """Handle tool call parsing error and raise ParseError."""
        print(f"[Agent Step Error] Converter failed to parse tool call: {error}")
        guidance = TOOL_CALL_PARSE_ERROR_GUIDANCE.format(error=error)

        self.history.add_tool_error(error)
        self.history.add_user_guidance(guidance)

        raise ParseError()

    def _handle_no_tool_call(self, response_str: str) -> None:
        """Handle case when no tool call is detected and raise NoToolCall."""
        print(f"[Agent Step {self.step_count}] No tool call found in response")

        # Check if response was likely truncated during a tool call
        if check_truncated_tool_call(response_str):
            print("[ERROR] Tool call appears incomplete - likely truncated!")
            print(f"[ERROR] Last 500 chars: {response_str[-500:]}")

        self.history.add_user_guidance(NO_TOOL_CALL_DETECTED_GUIDANCE)
        raise NoToolCall()

    async def _execute_tool(self, tool_name: str, tool_args: Dict, tool_call_id: str) -> Any:
        """Execute a tool and return output.

        Raises:
            ToolExecutionFailed: If tool execution fails
        """
        tool = self.tools[tool_name]

        try:
            output = await call_sync_from_async(
                tool.call,
                tool_args,
                agent=self,
                trajectory_id=self.trajectory_id,
            )

            # Record profiling stats if enabled
            if self._profile_enabled:
                try:
                    self._tool_calls_total += 1
                    if tool_name:
                        self._tool_calls_by_name[tool_name] += 1
                except Exception:
                    pass

            return output

        except Exception as e:
            # Tool invocation failed
            error_str = str(e)
            try:
                self.history.add_tool_error(error_str, tool_call_id)
            except Exception:
                self.history.add_tool_error("Tool failed with an exception.", tool_call_id)

            self.history.add_user_guidance(TOOL_INVOCATION_ERROR_GUIDANCE)
            raise ToolExecutionFailed()

    def _append_tool_output(self, output: Any, tool_call_id: str) -> None:
        """Append tool output to message history.

        Args:
            output: Tool output to append
            tool_call_id: ID of the tool call
        """
        try:
            self.history.add_tool_response(output, tool_call_id)

            if self._debug:
                preview = format_output_preview(output)
                print(f"[Tool Output Preview] {preview}")

        except Exception as e:
            print(f"[Agent Step Error] Error appending tool output to messages: {str(e)}")
            self.history.add_tool_error(str(e), tool_call_id)

    async def step(self):
        """Execute one agent step: LLM generation -> tool call -> tool execution.

        Returns:
            Tuple of (done, finish_reason, result)
        """
        self.step_count += 1
        print(f"[Agent Step {self.step_count}] instance={self.instance_id} traj={self.trajectory_id}")
        # logger.info(f"[Agent Step {self.step_count}] instance={self.instance_id} traj={self.trajectory_id}")

        result = None

        try:
            # 1. Prepare LLM input
            print(f"[Agent Input {self.step_count}]")
            # logger.info(f"[Agent Input {self.step_count}]")
            prompts, sampling_params = self._prepare_llm_input()

            # Check context window
            if self.response_token_len >= self.max_prompt_length:
                print(f"[Agent Step {self.step_count}] Stopping reason: context_window_exceeded. Stopping agent.")
                raise ContextWindowExceeded()

            # 2. Generate LLM response
            # TODO meta info
            response_str, meta_info = await retry_async(
                lambda: self._generate_with_recording(
                    prompts=prompts,
                    sampling_params=sampling_params,
                    request_id=self.agent_id,
                ),
                attempts=5,
            )

            # stop_reason = meta_info["finish_reason"]
            print(f"[Agent Step {self.step_count}] LLM response: {response_str}.")
            #logger.info(f"[Agent Step {self.step_count}] LLM response: {response_str}.")
            #print("==========")
            #print(self.history.messages)
        
            # logger.info(f"[Agent Step {self.step_count}] LLM response: {response_str}.")

            # Add assistant message to history
            self.history.add_assistant(response_str)

            # Check if generation stopped due to length

            # 3. Parse tool call from response
            tool_call, parse_error = parse_tool_call(response_str, self.tool_params)
            # print(f"[Agent Step {self.step_count}] tool params: {self.tool_params}.")
            print("======tool call=====")
            print(tool_call)

            # Handle parse error
            if parse_error:
                if continue_even_exception:
                    print("===========tool call: parse_error================")
                    print("======tool call=====")
                    print(tool_call)
                    #logger.info(tool_call)
                    result = StepResult.continuing(f"error: {str(parse_error)}. \n IMPORTANT: you must follow the function call format call below: \n {function_call_format}")
                    print(result.to_tuple)
                    #logger.info(result.to_tuple)
                    return result.to_tuple()
                else:
                   print("=======handle_parse_error=========")
                   self._handle_parse_error(parse_error) 

            # Handle no tools scenario
            if not self.tools:
                print(f"[Agent Step {self.step_count}] No tools provided, returning response.")
                result = StepResult.finished("FINISH", response_str)

            # Handle no tool call detected
            elif tool_call is None:
                # self._handle_no_tool_call(response_str)
                # TODO
                print("DETECT NO TOOL IS CALLED!!!!!!")
                #print(self.history.get_messages())
                self.history.add_assistant(f"\n NOTICE: DETECT NO TOOL IS CALLED, You SHOULD chose a tool to get output in the format like: {function_call_format}")
                result = StepResult.continuing(f"\n NOTICE: DETECT NO TOOL IS CALLED, You SHOULD chose a tool to get output in the format like: {function_call_format}")
                
            else:
                # 4. Extract tool information
                print(f"[Agent Step {self.step_count}] Tool call detected. Extract tool information")
                tool_name, tool_args = extract_tool_info(tool_call)
                tool_call_id = tool_call.get("id")

                # Validate tool exists
                if tool_name not in self.tools:
                    self.history.add_user_guidance(json.dumps({"error": f"Tool '{tool_name}' not found."}))
                    result = StepResult.continuing(response_str)
                else:
                    # 5. Execute tool
                    output = await self._execute_tool(tool_name, tool_args, tool_call_id)
                    print("=========tool execute===========")
                    print(output)

                    # 6. Check if finish tool was called
                    if tool_name == "finish":
                        print(f"[Agent Step {self.step_count}] Finish tool called. Stopping agent.")
                        result = StepResult.finished("FINISH_TOOL", output)
                        # TODO verify the answers
                        # TODO log
                        logger.info(f"History: {self.history.get_messages()}")
        
                    else:
                        # Continue agent loop
                        result = StepResult.continuing(response_str)
                        if self.step_count > self.max_iterations * 0.9:
                            self.history.add_assistant(f"\nNOTICE: You have {self.max_iterations-self.step_count} Interation left, so you should hurry up to return a final result with the 'finish' tool")
                            result = StepResult.continuing(f"\nNOTICE: You have {self.max_iterations-self.step_count} Interation left, so you should hurry up to return a final result with the 'finish' tool")
                        # 7. Append tool output to history only if output is not None
                        # Some tools (like next_with_summary) embed feedback in user message
                        # and return None to skip adding tool output
                        if output is not None:
                            # print(f"[Tool Output step {self.step_count}] {output}")
                            self._append_tool_output(output, tool_call_id)
                        else:
                            print(f"[Tool Output step {self.step_count}] No output (feedback embedded in user message)")

        except StepException as e:
            # Handle expected control flow exceptions
            print(f"[Agent Step Error] Error during step: {str(e)}")
            result = e.step_result

        except Exception as e:
            # Handle unexpected errors
            print(f"[Agent Step Error] Error during step: {str(e)}")
            print(f"In details：")
            traceback.print_exc() 
            result = StepResult.finished(f"error: {str(e)}", None)

        # Single exit point
        return result.to_tuple()

    async def run(self, instruction: List[Dict], instance: Dict | None = None) -> List[str]:
        """Run the agent till the end with the provided user input.
        Optionally accepts an instance payload for tools (stored on self.instance).
        """
        self.instance = instance
        self._init_message(instruction)
        result = None
        finish_reason = None
        while self.step_count < self.max_iterations:
            try:
                done, finish_reason, result = await self.step()
                if done:
                    break
            except Exception as e:
                finish_reason = f"error: {str(e)}"
                print(f"[Agent Run Error] Exception during step: {str(e)}")
                # traceback
                print(traceback.format_exc())
                break
        else:  # If we exit the loop without hitting a break, it means we reached max iterations
            finish_reason = "max_iterations_reached"

        return finish_reason, result

    def get_messages(self) -> List[dict]:
        print('============get_messages: fn to non==============')
        # print(convert_fncall_messages_to_non_fncall_messages(self.history.messages, self.tool_params))
        return convert_fncall_messages_to_non_fncall_messages(self.history.messages, self.tool_params)

    def get_transitions(self) -> List[Transition]:
        """Return the list of transitions recorded during agent execution.

        Each transition contains:
        - ob: Observation with input_ids (tokens fed to LLM)
        - ac: TokensWithLogprobs with output_tokens, logprobs, and generated text
        - reward: Float reward value (default 0.0, can be updated based on outcomes)
        - episode_done: Boolean indicating if episode finished
        - metrics: Dict with finish_reason, response_length, and other metadata
        """
        return self.transitions

    def _init_message(self, instruction: List[Dict]) -> None:
        """Initialize the agent's message history with the provided instruction.

        Automatically collects system prompt prefixes from registered tools and prepends them
        to the system message if present.
        """
        if not isinstance(instruction, list):
            raise ValueError("Instruction must be a list of messages.")

        for msg in instruction:
            if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                raise ValueError("Each message must be a dictionary with 'role' and 'content'.")

        # Collect system prompt prefixes from registered tools
        tool_prefixes = []
        for tool_name, tool in self.tools.items():
            prefix = tool.get_system_prompt_prefix()
            if prefix:
                print(f'tool_prefixes: tool name:{tool_name}, prefix:{prefix}')
                tool_prefixes.append(prefix)

        # Prepend tool prefixes to system message if any exist
        if tool_prefixes:
            print('=======tool_prefixes========')
            print(tool_prefixes)
            processed_instruction = copy.deepcopy(instruction)
            # Combine all tool prefixes
            combined_prefix = "\n\n---\n\n".join(tool_prefixes)

            # Find the first system message
            system_msg_found = False
            for msg in processed_instruction:
                if msg.get("role") == "system":
                    # Prepend tool prefixes to existing system message
                    msg["content"] = combined_prefix + "\n\n---\n\n" + msg["content"]
                    system_msg_found = True
                    break

            # If no system message exists, create one at the beginning
            if not system_msg_found:
                processed_instruction.insert(0, {"role": "system", "content": combined_prefix})

            print(processed_instruction)
            self.history.initialize(processed_instruction)
        else:
            self.history.initialize(instruction)

        print('=============instruction initialized===============')
        print(self.history.messages)

    # Expose profiling snapshot for upstream aggregation
    def get_tool_profile(self) -> Dict[str, Any]:
        if not self._profile_enabled:
            return None
        try:
            return {
                "tool_calls_total": int(self._tool_calls_total),
                "tool_calls_by_name": dict(self._tool_calls_by_name),
            }
        except Exception:
            return None
