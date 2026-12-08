import openai
import httpx
import os
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Type, Optional, Any
from abc import ABC, abstractmethod
from pydantic import BaseModel
logger = logging.getLogger(__name__)

class LlmInterface(ABC):
    """Wrapper class for a unified text generation interface"""
    @abstractmethod
    def generate(self, chat_template:List[Dict[str,str]], temperature:float=1.0):
        pass

    @abstractmethod
    def stream(self, chat_template:List[Dict[str,str]]):
        pass

    def generate_structured(self, chat_template: List[Dict[str, str]], response_model: Type[BaseModel], temperature: float = 1.0):
        raise NotImplementedError("Structured generation is not supported by this LLM wrapper.")

    def ask(self, question:str) -> str:
        chat_template = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": question}
        ]
        return self.generate(chat_template)

    def ask_structured(self, question: str, response_model: Type[BaseModel], temperature: float = 1.0):
        chat_template = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": question},
        ]
        return self.generate_structured(chat_template, response_model=response_model, temperature=temperature)

class OpenAiWrapper(LlmInterface):
    def __init__(self, api_url:str, api_key:str, model_name:str):
        quiet_http_logs = str(os.getenv("IKEA_QUIET_HTTP_LOGS", "1")).strip().lower() not in {"0", "false", "no", "off"}
        if quiet_http_logs:
            logging.getLogger("httpx").setLevel(logging.WARNING)
            logging.getLogger("openai").setLevel(logging.WARNING)
            logging.getLogger("openai._base_client").setLevel(logging.WARNING)

        self._api_url = str(api_url or "").strip()
        if self._api_url.rstrip('/') != 'https://api.openai.com/v1':
            raise ValueError('This package uses the direct OpenAI endpoint')
        self.model_name = str(model_name).strip()

        client_kwargs = {
            "base_url": self._api_url,
            "api_key": api_key,
        }
        # Add explicit HTTP timeout to prevent indefinite hangs on slow/stalled API calls.
        # Default: 300s per request (configurable via IKEA_LLM_HTTP_TIMEOUT_SEC).
        _http_timeout = float(os.getenv("IKEA_LLM_HTTP_TIMEOUT_SEC", "300"))
        client_kwargs["timeout"] = httpx.Timeout(_http_timeout, connect=10.0)
        self.client = openai.OpenAI(**client_kwargs)
        self._structured_mode = os.getenv("IKEA_OPENAI_STRUCTURED_MODE", "auto").strip().lower() or "auto"
        self._debug_log_path = os.getenv(
            "IKEA_OPENAI_DEBUG_LOG",
            os.path.join("output", "debug", "openai_structured_debug.jsonl"),
        )
        disable_temp_env = str(os.getenv("IKEA_OPENAI_DISABLE_TEMPERATURE", "0")).strip().lower()
        self._force_disable_temperature = disable_temp_env in {"1", "true", "yes", "on"}
        # Some model/endpoints reject temperature in chat.completions.
        # Some GPT-5 endpoints only support default temperature=1 and reject custom values.
        # Pre-disable to avoid first-call 400 noise, while keeping runtime fallback for other models.
        self._temperature_enabled = (not self._force_disable_temperature) and (not self._is_gpt5_family(self.model_name))
        # Runtime capabilities toggles discovered on first failures.
        self._can_parse = True
        self._can_json_schema = True
        self._can_json_object = True

    @staticmethod
    def _is_gpt5_family(model_name: str) -> bool:
        name = str(model_name or "").strip().lower()
        if not name:
            return False
        if name.startswith("gpt-5"):
            return True
        # Handle routed names like "@prefix/gpt-5".
        tail = name.rsplit("/", 1)[-1]
        return tail.startswith("gpt-5")

    def _should_send_temperature(self, temperature: Optional[float]) -> bool:
        if not self._temperature_enabled or temperature is None:
            return False
        # Sending default 1.0 is unnecessary and can trigger compatibility errors on some endpoints.
        try:
            return abs(float(temperature) - 1.0) > 1e-9
        except Exception:
            return True



    @staticmethod
    def _safe_mkdir_for_file(path: str) -> None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    def _debug_event(self, event: Dict[str, object]) -> None:
        try:
            self._safe_mkdir_for_file(self._debug_log_path)
            payload = {
                "ts": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                "run_id": str(os.getenv("IKEA_RUN_ID", "") or ""),
                "trace_dir": str(os.getenv("IKEA_TRACE_DIR", "") or ""),
                "model": self.model_name,
                "structured_mode": self._structured_mode,
            }
            payload.update(event or {})
            with open(self._debug_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @staticmethod
    def _extract_error_text(exc: Exception) -> str:
        parts = [str(exc)]
        resp = getattr(exc, "response", None)
        if resp is not None:
            try:
                body = getattr(resp, "text", "")
                if body:
                    parts.append(str(body))
            except Exception:
                pass
        err_obj = getattr(exc, "body", None)
        if err_obj:
            try:
                parts.append(json.dumps(err_obj, ensure_ascii=False))
            except Exception:
                parts.append(str(err_obj))
        return " | ".join([p for p in parts if p])

    def _is_temperature_unsupported(self, exc: Exception) -> bool:
        text = self._extract_error_text(exc).lower()
        if "temperature" not in text:
            return False
        markers = ["unsupported", "not supported", "unknown parameter", "invalid parameter", "not allowed"]
        return any(m in text for m in markers)

    def _audited_request(self, method, kwargs):
        return method(**kwargs)

    def _chat_create(self, messages: List[Dict[str, str]], temperature: float = 1.0, response_format=None):
        kwargs = {
            "model": self.model_name,
            "messages": messages,
        }
        if getattr(self, "max_new_tokens", None):
            key = "max_completion_tokens" if self._is_gpt5_family(self.model_name) else "max_tokens"
            kwargs[key] = self.max_new_tokens
        if response_format is not None:
            kwargs["response_format"] = response_format
        used_temperature = False
        if self._should_send_temperature(temperature):
            kwargs["temperature"] = temperature
            used_temperature = True

        try:
            return self._audited_request(self.client.chat.completions.create, kwargs)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            self._debug_event(
                {
                    "event": "chat_create_error",
                    "status_code": status_code,
                    "used_temperature": used_temperature,
                    "response_format_type": (response_format or {}).get("type") if isinstance(response_format, dict) else str(type(response_format)),
                    "error": self._extract_error_text(exc),
                }
            )
            if status_code == 400 and used_temperature and self._is_temperature_unsupported(exc):
                self._temperature_enabled = False
                logger.warning("[OPENAI] Disabling temperature after 400 unsupported_parameter: %s", self._extract_error_text(exc))
                self._debug_event({"event": "temperature_disabled", "reason": self._extract_error_text(exc)})
                kwargs.pop("temperature", None)
                return self._audited_request(self.client.chat.completions.create, kwargs)
            raise

    def _chat_parse(self, messages: List[Dict[str, str]], response_model: Type[BaseModel], temperature: float = 1.0):
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "response_format": response_model,
        }
        used_temperature = False
        if self._should_send_temperature(temperature):
            kwargs["temperature"] = temperature
            used_temperature = True

        try:
            return self._audited_request(self.client.beta.chat.completions.parse, kwargs)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            self._debug_event(
                {
                    "event": "chat_parse_error",
                    "status_code": status_code,
                    "used_temperature": used_temperature,
                    "error": self._extract_error_text(exc),
                }
            )
            if status_code == 400 and used_temperature and self._is_temperature_unsupported(exc):
                self._temperature_enabled = False
                logger.warning("[OPENAI] Disabling temperature for parse after 400: %s", self._extract_error_text(exc))
                self._debug_event({"event": "temperature_disabled_parse", "reason": self._extract_error_text(exc)})
                kwargs.pop("temperature", None)
                return self._audited_request(self.client.beta.chat.completions.parse, kwargs)
            raise

    def _validate_structured_text(self, text: str, response_model: Type[BaseModel]):
        payload = str(text or "").strip()
        if not payload:
            raise ValueError("OpenAI structured response is empty")
        return response_model.model_validate_json(payload)

    def _build_json_schema_response_format(self, response_model: Type[BaseModel]):
        schema = response_model.model_json_schema()
        is_wrapped = False

        def _tighten_object_schema(node):
            if not isinstance(node, dict):
                return
            if node.get("type") == "object":
                node["additionalProperties"] = False
                props = node.get("properties")
                if isinstance(props, dict):
                    # OpenAI strict json_schema requires required[] to include every property key.
                    node["required"] = list(props.keys())
                    for _, sub in props.items():
                        _tighten_object_schema(sub)

            for key in ("items", "anyOf", "oneOf", "allOf", "not", "if", "then", "else"):
                val = node.get(key)
                if isinstance(val, list):
                    for item in val:
                        _tighten_object_schema(item)
                elif isinstance(val, dict):
                    _tighten_object_schema(val)

            defs = node.get("$defs")
            if isinstance(defs, dict):
                for _, sub in defs.items():
                    _tighten_object_schema(sub)

        # OpenAI json_schema generally expects top-level object.
        # RootModel[List[...]] and other non-object roots are wrapped into {"data": ...}.
        if schema.get("type") != "object":
            inner = dict(schema)
            lifted_defs = inner.pop("$defs", None)
            schema = {
                "type": "object",
                "properties": {"data": inner},
                "required": ["data"],
                "additionalProperties": False,
            }
            if isinstance(lifted_defs, dict) and lifted_defs:
                schema["$defs"] = lifted_defs
            is_wrapped = True

        _tighten_object_schema(schema)

        schema_name = "{}_schema".format(getattr(response_model, "__name__", "response_model")).lower()
        schema_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in schema_name)
        if not schema_name:
            schema_name = "response_schema"

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        }
        return response_format, is_wrapped

    def _validate_structured_payload(self, payload_text: str, response_model: Type[BaseModel], wrapped: bool):
        if not wrapped:
            return self._validate_structured_text(payload_text, response_model)

        payload = str(payload_text or "").strip()
        if not payload:
            raise ValueError("OpenAI wrapped structured response is empty")
        obj = json.loads(payload)
        if "data" not in obj:
            raise ValueError("OpenAI wrapped structured response missing 'data' field")
        return response_model.model_validate(obj["data"])

    @staticmethod
    def _model_root_is_object(response_model: Type[BaseModel]) -> bool:
        try:
            schema = response_model.model_json_schema()
            return schema.get("type") == "object"
        except Exception:
            return True

    @staticmethod
    def _messages_contain_json_word(messages: List[Dict[str, str]]) -> bool:
        joined = "\n".join([str(m.get("content", "")) for m in (messages or [])]).lower()
        return "json" in joined

    def generate(self, chat_template:List[Dict[str,str]], temperature:float=1.0):
        completion = self._chat_create(messages=chat_template, temperature=temperature)
        return completion.choices[0].message.content

    def generate_structured(self, chat_template: List[Dict[str, str]], response_model: Type[BaseModel], temperature: float = 1.0):
        mode = self._structured_mode
        strict_only = mode.endswith("_only")
        effective_mode = mode[:-5] if strict_only else mode
        root_is_object = self._model_root_is_object(response_model)

        # 0) Server-side JSON Schema mode (true structured output)
        use_json_schema = effective_mode in ("auto", "json_schema") and self._can_json_schema
        if use_json_schema:
            try:
                response_format, wrapped = self._build_json_schema_response_format(response_model)
                self._debug_event(
                    {
                        "event": "structured_attempt",
                        "mode": "json_schema",
                        "response_model": getattr(response_model, "__name__", str(response_model)),
                        "wrapped_root": wrapped,
                    }
                )
                completion = self._chat_create(
                    messages=chat_template,
                    temperature=temperature,
                    response_format=response_format,
                )
                content = completion.choices[0].message.content
                self._debug_event({"event": "structured_success", "mode": "json_schema"})
                return self._validate_structured_payload(content, response_model, wrapped=wrapped)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 400 or "400" in str(exc):
                    self._can_json_schema = False
                    logger.warning("[STRUCTURED] json_schema disabled due to 400: %s", self._extract_error_text(exc))
                    if strict_only and effective_mode == "json_schema":
                        raise NotImplementedError(
                            "OpenAI json_schema mode is not supported by current model/endpoint: {}".format(exc)
                        )
                else:
                    raise

        # 1) Native parse path (best when endpoint/model supports it)
        use_parse = effective_mode in ("auto", "parse") and self._can_parse and root_is_object
        if use_parse:
            try:
                self._debug_event(
                    {
                        "event": "structured_attempt",
                        "mode": "parse",
                        "response_model": getattr(response_model, "__name__", str(response_model)),
                    }
                )
                completion = self._chat_parse(messages=chat_template, response_model=response_model, temperature=temperature)
                message = completion.choices[0].message
                if getattr(message, "parsed", None) is not None:
                    self._debug_event({"event": "structured_success", "mode": "parse"})
                    return message.parsed
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 400 or "400" in str(exc):
                    self._can_parse = False
                    logger.warning("[STRUCTURED] parse disabled due to 400: %s", self._extract_error_text(exc))
                    if strict_only and effective_mode == "parse":
                        raise NotImplementedError(
                            "OpenAI parse mode is not supported by current model/endpoint: {}".format(exc)
                        )
                else:
                    raise

        # 2) JSON-object response_format path (widely supported)
        use_json_object = effective_mode in ("auto", "json_object") and self._can_json_object
        if use_json_object:
            try:
                json_messages = list(chat_template)
                if not self._messages_contain_json_word(json_messages):
                    json_messages = [{"role": "system", "content": "Return strictly valid JSON."}] + json_messages

                wrapped_for_json_object = not root_is_object
                if wrapped_for_json_object:
                    wrapper_hint = (
                        "Return a JSON object with a single key 'data'. "
                        "The value of 'data' must contain the full target payload."
                    )
                    json_messages = json_messages + [{"role": "user", "content": wrapper_hint}]

                self._debug_event(
                    {
                        "event": "structured_attempt",
                        "mode": "json_object",
                        "response_model": getattr(response_model, "__name__", str(response_model)),
                    }
                )
                completion = self._chat_create(
                    messages=json_messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                content = completion.choices[0].message.content
                self._debug_event({"event": "structured_success", "mode": "json_object"})
                return self._validate_structured_payload(content, response_model, wrapped=wrapped_for_json_object)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 400 or "400" in str(exc):
                    self._can_json_object = False
                    logger.warning("[STRUCTURED] json_object disabled due to 400: %s", self._extract_error_text(exc))
                    if strict_only and effective_mode == "json_object":
                        raise NotImplementedError(
                            "OpenAI json_object mode is not supported by current model/endpoint: {}".format(exc)
                        )
                else:
                    raise

        if strict_only and effective_mode in ("json_schema", "parse", "json_object"):
            raise NotImplementedError(
                "All server-side structured modes failed for this endpoint/model. "
                "Switch model/endpoint or use IKEA_OPENAI_STRUCTURED_MODE=auto."
            )

        # 3) Final fallback: force model to output strict JSON via prompt
        schema = response_model.model_json_schema()
        user_hint = (
            "\n\nReturn STRICT JSON only (no markdown, no prose). "
            "The JSON must validate against this schema:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        forced_messages = list(chat_template)
        if not self._messages_contain_json_word(forced_messages):
            forced_messages = [{"role": "system", "content": "Return strictly valid JSON."}] + forced_messages
        forced_messages = forced_messages + [{"role": "user", "content": user_hint}]
        wrapped_for_prompt = not root_is_object
        if wrapped_for_prompt:
            forced_messages = forced_messages + [
                {
                    "role": "user",
                    "content": "Output must be a JSON object with key 'data' that contains the target payload.",
                }
            ]
        self._debug_event({"event": "structured_attempt", "mode": "prompt_json_fallback", "response_model": getattr(response_model, "__name__", str(response_model))})
        raw = self.generate(forced_messages, temperature=temperature)
        try:
            validated = self._validate_structured_payload(raw, response_model, wrapped=wrapped_for_prompt)
            self._debug_event({"event": "structured_success", "mode": "prompt_json_fallback"})
            return validated
        except Exception as exc:
            self._debug_event({"event": "structured_failure", "mode": "prompt_json_fallback", "error": str(exc)})
            raise

    def stream(self, chat_template:List[Dict[str,str]]):
        completion = self.client.chat.completions.create(model=self.model_name, messages=chat_template, stream=True)
        for chunk in completion:
            if chunk.choices[0].delta.content is not None:
                yield chunk.choices[0].delta.content
