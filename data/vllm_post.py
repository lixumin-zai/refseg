import json
import base64
import asyncio
import os
from dotenv import load_dotenv
from typing import Dict, Any, List, Tuple
import httpx
import logging
from usage import ModelUsage
from setup_logging import get_request_id

load_dotenv()

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s - line : %(lineno)s - %(funcName)s : %(message)s', 
                    level=logging.INFO, 
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class VLLMPost:
    def __init__(
        self, 
        task_name: str,
        base_url: str, 
        api_key: str,
        model_name: str,
        base_config: Dict[str, Any],
        system_prompt: str,
    ):
        self.task_name = task_name
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.base_config = base_config
        self.system_prompt = system_prompt

    def _get_prompt(
        self, 
        image_data: str,
        prompt_text: str,
        example: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        mime_type = "image/png"


        if self.system_prompt:
            messages = [
                {
                    "role": "system",
                    "content": self.system_prompt
                }
            ]
        else:
            messages = []

        if example:
            messages.extend(
                example
            )

        if image_data:
            if "http" in image_data:
                messages.append( 
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": image_data
                                }
                            }
                        ]
                    }
                )
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{image_data}"
                                }
                            }
                        ]
                    }
                )
        else:
             messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                    ]
                }
            )
        # logger.info(f"请求消息: {json.dumps(messages, ensure_ascii=False, indent=4)}")
        return messages

    async def LLM_VIE(self, image_data: str, prompt_text: str, example: dict={}) -> Tuple[str, int, int, int]:
        """生成代码并验证无头环境兼容性"""
        messages = self._get_prompt(image_data, prompt_text, example)
        logger.info(f"请求模型: {self.model_name}") 
        # logger.info(f"请求消息: {json.dumps(messages, ensure_ascii=False, indent=4)}")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        # Construct payload
        payload = {
            "model": self.model_name,
            "messages": messages
        }
        
        # Merge base_config logic similar to OpenAI client behavior
        config_copy = self.base_config.copy()
        
        # If extra_body exists, merge its content to top level
        if "extra_body" in config_copy:
            extra_body = config_copy.pop("extra_body")
            if isinstance(extra_body, dict):
                payload.update(extra_body)
        
        # Merge remaining config (max_tokens, temperature, etc.)
        payload.update(config_copy)
        # print(payload)

        try:
            async with httpx.AsyncClient(timeout=240.0) as client:
                # Ensure base_url doesn't end with slash if we append /chat/completions, 
                # or handle it carefully. OpenAI base_url often implies root.
                # If user provides "https://api.example.com/v1", we append "/chat/completions"
                url = self.base_url.rstrip('/')
                if not url.endswith("chat/completions"):
                     url = f"{url}/chat/completions"

                response = await client.post(
                    url,
                    headers=headers,
                    json=payload
                )

            if response.status_code != 200:
                logger.error(f"API 请求失败: {response.status_code} - {response.text}")
                return "", ModelUsage(
                    task_name=self.task_name,
                    model=self.model_name,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    prompt_tokens_details={},
                    completion_tokens_details={},
                    session_id=get_request_id().split("_")[0]
                )

            resp_json = response.json()
            
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            reasoning_tokens = 0

            if "usage" in resp_json:
                usage = resp_json["usage"]
                prompt_tokens = usage.get("prompt_tokens", 0)
                completion_tokens = usage.get("completion_tokens", 0)
                total_tokens = usage.get("total_tokens", 0)
                
                if "completion_tokens_details" in usage:
                    details = usage["completion_tokens_details"]
                    reasoning_tokens = details.get("reasoning_tokens", 0)

                # print(f"prompt_tokens: {prompt_tokens}")
                # print(f"completion_tokens: {completion_tokens}")
                # print(f"total_tokens: {total_tokens}")
                # print(f"reasoning_tokens: {reasoning_tokens}")
                usage = ModelUsage(
                    task_name=self.task_name,
                    model=self.model_name,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    prompt_tokens_details=usage["prompt_tokens_details"],
                    completion_tokens_details=usage["completion_tokens_details"],
                    session_id=get_request_id().split("_")[0]
                )
                print(f"Metric:{usage.model_dump_json()}")
            else:
                logger.error(f"错误: 响应中未包含 usage 字段。响应: {json.dumps(resp_json, ensure_ascii=False, indent=2)}")
                usage = ModelUsage(
                    task_name=self.task_name,
                    model=self.model_name,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    prompt_tokens_details={},
                    completion_tokens_details={},
                    session_id=get_request_id().split("_")[0]
                )

            raw_content = ""
            if "choices" in resp_json and len(resp_json["choices"]) > 0:
                choice = resp_json["choices"][0]
                if "message" in choice and "content" in choice["message"]:
                    raw_content = choice["message"]["content"]
            else:
                error_msg = f"API 响应格式不正确或 message.content 为空。响应: {json.dumps(resp_json, ensure_ascii=False, indent=2)}"
                logger.error(f"错误: {error_msg}")
                return "", usage
            print(raw_content)
            return raw_content, usage

        except Exception as e:
            import traceback
            logger.error(f"请求模型 {self.model_name} 发生错误:\n")
            traceback.print_exc()
            return "", ModelUsage(
                    task_name=self.task_name,
                    model=self.model_name,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    prompt_tokens_details={},
                    completion_tokens_details={},
                    session_id=get_request_id().split("_")[0]
                )