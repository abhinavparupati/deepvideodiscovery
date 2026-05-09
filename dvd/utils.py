import base64
import copy
import json
import os
import random
import re
import time
from io import BytesIO
from mimetypes import guess_type

import cv2
import requests
from azure.identity import AzureCliCredential

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore

import dvd.config as config


_LAST_REQUEST_TS: dict[str, float] = {}
_DAILY_QUOTA_EXHAUSTED = False
_LOCAL_EMBEDDING_MODEL = None


def is_placeholder_answer(text: str | None) -> bool:
    if text is None:
        return True
    normalized = str(text).strip()
    if not normalized:
        return True
    lowered = normalized.lower()
    if lowered in {"finish", "answer to the user's question.", "answer to the users question."}:
        return True
    if lowered.startswith("answer to the user's question"):
        return True
    if lowered.startswith("answer to the users question"):
        return True
    if "[insert" in lowered or "<insert" in lowered:
        return True
    if "{\"answer\":{\"type\":\"string\"" in lowered:
        return True
    if "\"type\":\"string\"" in lowered and "\"description\"" in lowered and "answer" in lowered:
        return True
    if "\"description\":\"the main speaker talked about" in lowered:
        return True

    def _has_real_answer(obj) -> bool:
        if isinstance(obj, dict):
            if "answer" in obj:
                value = obj.get("answer")
                if isinstance(value, str):
                    return not is_placeholder_answer(value)
                if value is None:
                    return False
                return True
            if "arguments" in obj and isinstance(obj["arguments"], dict):
                return _has_real_answer(obj["arguments"])
        return False

    try:
        parsed = json.loads(normalized)
        if isinstance(parsed, dict):
            if parsed.get("name") == "finish":
                return not _has_real_answer(parsed)
            if not _has_real_answer(parsed):
                return True
    except Exception:
        pass

    fenced = re.findall(r"```(?:json)?\s*(.*?)```", normalized, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict) and parsed.get("name") == "finish":
                return not _has_real_answer(parsed)
        except Exception:
            continue

    if "\"name\": \"finish\"" in lowered and "\"answer\"" not in lowered:
        return True
    if lowered.startswith("{\"name\":\"finish\"") and "answer" not in lowered:
        return True
    return False


def _is_local_endpoint(endpoint: str | None) -> bool:
    if not endpoint:
        return False
    lowered = endpoint.lower()
    return any(
        token in lowered
        for token in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "ollama", "lmstudio")
    )


def _get_local_embedding_model():
    global _LOCAL_EMBEDDING_MODEL
    if _LOCAL_EMBEDDING_MODEL is not None:
        return _LOCAL_EMBEDDING_MODEL
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is required for local embeddings")
    _LOCAL_EMBEDDING_MODEL = SentenceTransformer(config.LOCAL_EMBEDDING_MODEL_NAME)
    return _LOCAL_EMBEDDING_MODEL


def _default_min_interval_seconds() -> float:
    # GitHub Models commonly has tight per-minute limits for free-tier usage.
    if config.MODEL_PROVIDER == "local" or _is_local_endpoint(config.OPENAI_BASE_URL):
        return float(os.environ.get("DVD_MIN_SECONDS_BETWEEN_CALLS", "0"))
    if "models.inference.ai.azure.com" in config.OPENAI_BASE_URL:
        return float(os.environ.get("DVD_MIN_SECONDS_BETWEEN_CALLS", "61"))
    return float(os.environ.get("DVD_MIN_SECONDS_BETWEEN_CALLS", "0"))


def _throttle_before_request(rate_key: str) -> None:
    min_interval = _default_min_interval_seconds()
    if min_interval <= 0:
        return
    now = time.time()
    last = _LAST_REQUEST_TS.get(rate_key, 0.0)
    wait_for = min_interval - (now - last)
    if wait_for > 0:
        print(f"Throttling {rate_key}: sleeping {wait_for:.2f}s to respect provider limits.")
        time.sleep(wait_for)
    _LAST_REQUEST_TS[rate_key] = time.time()


def _extract_retry_after_seconds(error_text: str) -> float | None:
    # Matches messages like: "Please wait 37 seconds before retrying."
    match = re.search(r"wait\s+(\d+)\s+seconds", error_text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def retry_with_exponential_backoff(
    func,
    initial_delay: float = 1,
    exponential_base: float = 2,
    jitter: bool = True,
    max_retries: int = 8,
):
    """Retry a function with exponential backoff."""

    def wrapper(*args, **kwargs):
        global _DAILY_QUOTA_EXHAUSTED
        # Initialize variables
        num_retries = 0
        delay = initial_delay
        max_sleep = float(os.environ.get("DVD_MAX_RETRY_SLEEP_SECONDS", "120"))

        if _DAILY_QUOTA_EXHAUSTED:
            print("Daily quota already exhausted; skipping request.")
            return None

        # Loop until a successful response or max_retries is hit or an exception is raised
        while True:
            try:
                return func(*args, **kwargs)
            # Raise exceptions for any errors not specified
            except Exception as e:
                if "rate limit" in str(e).lower() or "timed out" in str(e) \
                                    or "Too Many Requests" in str(e) or "Forbidden for url" in str(e) \
                                    or "internal" in str(e).lower():
                    # Increment retries
                    num_retries += 1

                    # Check if max retries has been reached
                    if num_retries > max_retries:
                        print("Max retries reached. Exiting.")
                        return None

                    err_text = str(e)
                    if "UserByModelByDay" in err_text or "per 86400s" in err_text:
                        _DAILY_QUOTA_EXHAUSTED = True
                        print(f"Daily quota reached, skipping retry: {err_text}")
                        return None
                    hint_wait = _extract_retry_after_seconds(err_text)
                    # If server tells us how long to wait, trust that first.
                    if hint_wait is not None:
                        delay = max(delay, hint_wait + 1.0)
                    else:
                        delay *= exponential_base * (1 + jitter * random.random())
                    delay = min(delay, max_sleep)
                    print(f"Retrying in {delay} seconds for {err_text}...")
                    # Sleep for the delay
                    time.sleep(delay)
                else:
                    print(str(e))
                    return None

    return wrapper

# Function to encode a local image into data URL
def local_image_to_data_url(image_path):
    # Guess the MIME type of the image based on the file extension
    mime_type, _ = guess_type(image_path)
    if mime_type is None:
        mime_type = "application/octet-stream"  # Default MIME type if none is found

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image from path: {image_path}")
    # Read and encode the image file
    with open(image_path, "rb") as image_file:
        base64_encoded_data = base64.b64encode(image_file.read()).decode("utf-8")

    # Construct the data URL
    return f"data:{mime_type};base64,{base64_encoded_data}"

@retry_with_exponential_backoff
def call_openai_model_with_tools(  
    messages,
    endpoints,
    model_name,
    api_key: str = None,
    tools: list = [],  # List of tool definitions
    image_paths: list = [],  
    max_tokens: int = 4096,  
    temperature: float = 0.0,  
    tool_choice: str = "auto",  # Can be "auto", "none", or a specific tool
    return_json: bool = False,
) -> dict:  
    if _DAILY_QUOTA_EXHAUSTED:
        return None
    use_local_endpoint = config.MODEL_PROVIDER == "local" or _is_local_endpoint(config.OPENAI_BASE_URL)
    if api_key and not use_local_endpoint:
        headers = {  
            "Content-Type": "application/json",  
            'Authorization': 'Bearer ' + api_key
        }
        endpoint = config.OPENAI_BASE_URL
        _throttle_before_request(f"chat::{model_name}::{endpoint}")
        url = f"{endpoint}/chat/completions"
    elif use_local_endpoint:
        headers = {
            "Content-Type": "application/json",
        }
        endpoint = config.OPENAI_BASE_URL
        _throttle_before_request(f"chat::{model_name}::{endpoint}")
        url = f"{endpoint}/chat/completions"
    else:
        credential = AzureCliCredential()  
        token = credential.get_token('https://cognitiveservices.azure.com/')  
        headers = {  
            "Content-Type": "application/json",  
            'Authorization': 'Bearer ' + token.token  
        }  
        if isinstance(endpoints, str):
            endpoint = endpoints
        elif isinstance(endpoints, list):
            endpoint = random.choice(endpoints)
        else:
            raise ValueError("Endpoints must be a string or a list of strings.")
        _throttle_before_request(f"chat::{model_name}::{endpoint}")
        url = f"{endpoint}/openai/deployments/{model_name}/chat/completions?api-version=2025-03-01-preview"

    model = model_name
      
    payload = {  
        "model": model,
        "messages": copy.deepcopy(messages),  
        # "reasoning_effort": reasoning_effort,
    }  
    if return_json:
        payload["response_format"] = {"type": "json_object"}
  
    # Add tools to the payload if provided
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice
  
    if image_paths:
        # with mp.Pool(processes=min(len(image_paths), mp.cpu_count())) as pool:
        #     image_data_list = pool.map(local_image_to_data_url, image_paths)
        image_data_list = [local_image_to_data_url(image_path) for image_path in image_paths]
        payload['messages'].append({"role": "user", "content": []})
        for image_data in image_data_list:
            payload['messages'][-1]['content'].append({"type": "image_url", "image_url": {"url": image_data}})
      
    response = requests.post(url, headers=headers, json=payload, timeout=600)  
  
    if response.status_code != 200:
        error_text = response.text
        raise Exception(f"OpenAI API returned status {response.status_code}: {error_text}")  
      
    response_data = response.json()  
    
    # Get the message from the response
    message = response_data['choices'][0]['message']
    
    # Check if there's a tool call in the response
    if "tool_calls" in message:
        # Return the entire message object when tools are being used
        return message
    else:
        # If there's no tool call, just return the text content
        return {"content": message['content'].strip(), "tool_calls": None}

class AzureOpenAIEmbeddingService:  
    @staticmethod  
    @retry_with_exponential_backoff
    def get_embeddings(endpoints, model_name, input_text, api_key: str = None):  
        """  
        Call Azure OpenAI Embedding service and get embeddings for the input text.  
  
        :param api_key: Your Azure OpenAI API key.  
        :param endpoint: The endpoint URL for the OpenAI service.  
        :param model: The model name for generating embeddings.  
        :param input_text: The text for which you want to generate embeddings.  
        :return: The embeddings as a JSON response.  
        """  
        if _DAILY_QUOTA_EXHAUSTED:
            return []
        if config.MODEL_PROVIDER == "local" or _is_local_endpoint(config.OPENAI_BASE_URL):
            model = _get_local_embedding_model()
            if isinstance(input_text, str):
                texts = [input_text]
            else:
                texts = list(input_text)
            embeddings = model.encode(texts, normalize_embeddings=True)
            return [{"embedding": emb.tolist()} for emb in embeddings]
        if api_key:
            headers = {  
                "Content-Type": "application/json",  
                'Authorization': 'Bearer ' + api_key
            }
            endpoint = config.OPENAI_BASE_URL
            _throttle_before_request(f"embeddings::{model_name}::{endpoint}")
            url = f"{endpoint}/embeddings"
        else:
            if isinstance(endpoints, str):
                endpoint = endpoints
            elif isinstance(endpoints, list):
                endpoint = random.choice(endpoints)
            else:
                raise ValueError("Endpoints must be a string or a list of strings.")  
            # Define the URL for the embeddings endpoint  
            _throttle_before_request(f"embeddings::{model_name}::{endpoint}")
            url = f"{endpoint}/openai/deployments/{model_name}/embeddings?api-version=2023-05-15"  
    
            credential = AzureCliCredential()  
            token = credential.get_token('https://cognitiveservices.azure.com/')  
            headers = {  
                "Content-Type": "application/json",  
                'Authorization': 'Bearer ' + token.token  
            }
        
        model = model_name
        # Set up the payload for the request  
        payload = {  
            "input": input_text,
            "model": model
        }  
  
        # Make the request to the Azure OpenAI service  
        response = requests.post(url, headers=headers, data=json.dumps(payload))  
  
        # Check if the request was successful  
        if response.status_code == 200:  
            return response.json()['data']
        else:  
            response.raise_for_status()

def extract_answer(message: dict) -> str | None:
    """
    Extract the plain-text answer from an assistant message that may include
    tool calls.

    The function first checks the normal `content` field (for responses that
    are not using tools). If the assistant responded via a tool call, it
    attempts to parse the JSON string stored in
    `message["tool_calls"][i]["function"]["arguments"]` and returns the value
    associated with the key `"answer"`.

    Parameters
    ----------
    message : dict
        The assistant message returned by `call_openai_model_with_tools`.

    Returns
    -------
    str | None
        The extracted answer, or ``None`` if no answer could be found.
    """

    def _extract_from_obj(obj):
        if isinstance(obj, str):
            return obj.strip()
        if isinstance(obj, dict):
            for key in ("answer", "answer_text", "content", "description", "value"):
                if key in obj:
                    extracted = _extract_from_obj(obj[key])
                    if extracted:
                        return extracted
            for value in obj.values():
                if isinstance(value, (dict, list)):
                    extracted = _extract_from_obj(value)
                    if extracted:
                        return extracted
        if isinstance(obj, list):
            for item in obj:
                extracted = _extract_from_obj(item)
                if extracted:
                    return extracted
        return None

    def _extract_from_text(text: str):
        if not text:
            return None
        text = text.strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                # Tool-call stub emitted as plain text; only accept explicit finish answers.
                if parsed.get("name") != "finish":
                    return None
                extracted = _extract_from_obj(parsed.get("arguments", {}))
                return extracted if extracted else None
            extracted = _extract_from_obj(parsed)
            if extracted:
                return extracted
            return None
        except Exception:
            pass

        fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        for block in fenced:
            block = block.strip()
            try:
                parsed = json.loads(block)
                if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                    if parsed.get("name") != "finish":
                        return None
                    extracted = _extract_from_obj(parsed.get("arguments", {}))
                    return extracted if extracted else None
                extracted = _extract_from_obj(parsed)
                if extracted:
                    return extracted
                return None
            except Exception:
                pass

        patterns = [
            r'"answer"\s*:\s*"([^\"]+)"',
            r'"description"\s*:\s*"([^\"]+)"',
            r'Final answer\s*:\s*(.*)$',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
            if match:
                return match.group(1).strip()

        return text

    # Tool-based response
    for call in message.get("tool_calls") or []:
        args_json = call["function"]["arguments"]
        try:
            args = json.loads(args_json)
            if (answer := _extract_from_obj(args)):
                if not is_placeholder_answer(answer):
                    return answer
        except Exception:
            extracted = _extract_from_text(args_json)
            if extracted and not is_placeholder_answer(extracted):
                return extracted

    # Direct text response
    if (content := message.get("content")):
        extracted = _extract_from_text(content.strip())
        if extracted and not is_placeholder_answer(extracted):
            return extracted
    
    return None


if __name__ == "__main__":
    # Example for Azure
    # call_openai_model_with_tools(
    #     messages=[{"role": "user", "content": "Hello, how are you?"}],
    #     endpoints=["https://msra-im-openai-eus2.openai.azure.com"],
    #     model_name="o3",
    #     tools=[],
    #     image_paths=[],
    #     max_tokens=4096,
    #     temperature=0.0,
    #     tool_choice="auto",
    #     return_json=False,
    # )

    # Example for OpenAI
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        response = call_openai_model_with_tools(
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            endpoints=None, # Not used for OpenAI
            model_name="gpt-4o",
            api_key=api_key,
            tools=[],
            image_paths=[],
            max_tokens=4096,
            temperature=0.0,
            tool_choice="auto",
            return_json=False,
        )
        print(response)
    else:
        print("OPENAI_API_KEY environment variable not set.")