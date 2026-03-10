from typing import Any, List, TypedDict
from skyrl_agent.integrations.base import (
    AsyncInferBackend,
    GeneratorOutput,
    GeneratorInput,
    register_backend,
    BackendSpec,
)
import omegaconf
from loguru import logger
import os
import aiohttp

logger.add("token_test.log", level="INFO")


class OpenAIBackendConfig(TypedDict):
    model_name: str
    api_url: str


class OpenAIBackend(AsyncInferBackend):
    def __init__(self, infer_engine: Any, cfg: OpenAIBackendConfig):
        assert os.environ.get("OPENAI_API_KEY") is not None, "OPENAI_API_KEY is not set"
        self.model_name = cfg["model_name"]
        self.api_url = cfg["api_url"]
        try:
            self.model_max_len = cfg["model_max_len"]
        except omegaconf.errors.ConfigKeyError:
            logger.info("`model_max_len` not provided, using `max_position_embeddings` from the model config")
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(self.model_name)
            self.model_max_len = config.max_position_embeddings
            logger.info(f"Using `model_max_len` {self.model_max_len}")

    async def async_generate_prompts(self, prompts: str, sampling_params: dict, **kwargs) -> str:
        # NOTE: In some agents like OpenHands, the generate calls are from a different thread, so the session needs to be created in the same thread
        # TODO: support long lived session depending on the task
        # print("=========async_generate_prompts==========")
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:

            # headers = {"Content-Type": "application/json"}
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get("OPENAI_API_KEY")}"}
            if not isinstance(sampling_params, dict):
                sampling_params = dict(sampling_params)
            payload = sampling_params.copy()
            payload["model"] = self.model_name

            # TODO: user template might be applied twice here. need to double check.
            payload["messages"] = prompts
            # print("=========openai payload==========")
            # print(payload)
            # print(f"{self.api_url}/v1/completions")
            # print(headers)
            output = await session.post(f"{self.api_url}/v1/chat/completions", json=payload, headers=headers)
            output = await output.json()
            # print("=========openai output==========")
            # print(output)

            usage = output.get("usage") or {}

            meta_info = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "output_tokens": None,
                "finish_reason": None,
                "logprobs": None,
            }

            print("=========token===========")
            print(meta_info)
            logger.info(meta_info)

            choices = output.get("choices")
            if not choices or not isinstance(choices, list):
                logger.info(f"No 'choices' in output or choices is empty: {output}")
                return None, meta_info

            meta_info["finish_reason"] = choices[0].get("finish_reason")

            try:
                return output["choices"][0]["message"]["content"], meta_info
            except Exception as e:
                logger.info(f"Errored out while extracting first response from output {output} with exception {str(e)}")

    async def async_generate_ids(self, input_ids: List[int], sampling_params: dict, **kwargs) -> str:
        print("=========openai async_generate_ids==========")
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
            # headers = {"Content-Type": "application/json"}
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get("OPENAI_API_KEY")}"}
            if not isinstance(sampling_params, dict):
                sampling_params = dict(sampling_params)
            payload = sampling_params.copy()
            payload["model"] = self.model_name
            # payload["max_tokens"] = self.model_max_len - len(input_ids) - 1
            print(f"max tokens: {payload['max_tokens']}")

            payload["prompt"] = input_ids
            # print("=========openai payload==========")
            # print(payload)
            # print(f"{self.api_url}/v1/completions")
            # print(headers)
            output = await session.post(f"{self.api_url}/v1/completions", json=payload, headers=headers)
            # output = await session.post(f"{self.api_url}/v1/chat/completions", json=payload, headers=headers)
            output = await output.json()
            # print("=========openai output.json==========")
            # print(output)

        meta_info = {
            "output_tokens": None,
            "finish_reason": output["choices"][0]["finish_reason"],
            "logprobs": None,
        }

        return output["choices"][0]["text"], meta_info


class OpenAIGeneratorOutput(GeneratorOutput):
    def __init__(self, result: Any):
        self.result = result


class OpenAIGeneratorInput(GeneratorInput):
    def __init__(self, input_batch: Any):
        self.input_batch = input_batch


register_backend(
    "openai_server",
    BackendSpec(
        infer_backend_cls=OpenAIBackend,
        generator_output_cls=OpenAIGeneratorOutput,
        generator_input_cls=OpenAIGeneratorInput,
    ),
)
