from __future__ import annotations

import asyncio
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from pydantic import ValidationError

from src.config import AppConfig, load_config
from src.logging_setup import configure_logging
from src.openai_api.adapter import wrap_response
from src.openai_api.schemas import ChatCompletionRequest
from src.openai_api.streaming import build_sse_stream
from src.services.conversation_service import ConversationService

logger = logging.getLogger(__name__)


def _run_coro(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class _Handler(BaseHTTPRequestHandler):
    server_version = "MwsAssistant/0.1"
    sys_version = ""

    service: ConversationService = None  # type: ignore
    config: AppConfig = None  # type: ignore

    def log_message(self, format: str, *args) -> None:  # глушим стандартный шумный лог
        logger.info("http_request", extra={
            "client": self.address_string(),
            "line": format % args,
        })

    # -------- routing --------

    def do_GET(self) -> None:
        if self.path in ("/health", "/healthz"):
            self._write_json(200, {"status": "ok"})
            return
        self._write_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._write_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        try:
            body = self._read_body()
            request = ChatCompletionRequest.model_validate(body)
        except ValidationError as exc:
            self._write_json(400, {
                "error": {"message": "validation_error", "type": "invalid_request_error", "details": exc.errors()}
            })
            return
        except Exception as exc:
            self._write_json(400, {
                "error": {"message": f"bad_request: {exc}", "type": "invalid_request_error"}
            })
            return

        if request.stream:
            self._handle_stream(request)
            return
        self._handle_non_stream(request)

    # -------- helpers --------

    def _read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid json: {exc}") from exc

    def _write_json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle_non_stream(self, request: ChatCompletionRequest) -> None:
        try:
            text, metrics = _run_coro(self.service.handle_chat(request))
        except Exception as exc:
            logger.exception("chat_failed")
            self._write_json(500, {
                "error": {"message": f"internal_error: {exc}", "type": "server_error"}
            })
            return
        response = wrap_response(request, text)
        self._write_json(200, response.model_dump(mode="json"))

    def _handle_stream(self, request: ChatCompletionRequest) -> None:
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            # Для SSE длина ответа заранее неизвестна, поэтому закрываем соединение в конце.
            self.send_header("Connection", "close")
            self.end_headers()
        except Exception:
            return

        async def run() -> None:
            chunks = self.service.stream_chat(request)
            async for sse_bytes in build_sse_stream(request, chunks):
                try:
                    self.wfile.write(sse_bytes)
                    self.wfile.flush()
                except BrokenPipeError:
                    break

        try:
            _run_coro(run())
        except Exception:
            logger.exception("stream_failed")
        # После [DONE] закрываем соединение явно.
        self.close_connection = True


def build_server(config: Optional[AppConfig] = None,
                 service: Optional[ConversationService] = None) -> tuple[ThreadingHTTPServer, ConversationService]:
    config = config or load_config()
    configure_logging(config.log_level)
    service = service or ConversationService(config)

    class BoundHandler(_Handler):
        pass

    BoundHandler.service = service
    BoundHandler.config = config

    server = ThreadingHTTPServer((config.host, config.port), BoundHandler)
    return server, service


def main() -> None:
    config = load_config()
    server, _ = build_server(config)
    logger.info("server_listen", extra={"host": config.host, "port": config.port})
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("server_shutdown_requested")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
