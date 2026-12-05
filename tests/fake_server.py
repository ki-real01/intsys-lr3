"""Сервер-заглушка с интерфейсом llama-server: /apply-template, /tokenize, /props и /v1/chat/completions (response_format).

Токен — одно слово (разделитель — пробел или перевод строки): этого достаточно, чтобы проверить сборку по бюджету и
ход серии без настоящей модели. Ответ задаётся функцией answer(messages) -> строка JSON.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def count_words(text):
    return len(re.findall(r"\S+", text))


class FakeLLM:
    def __init__(self, answer=None, slots=1):
        self.slots = slots
        self.requests = []
        self.answer = answer or (lambda messages: json.dumps({"label": "NOINFO", "doc_id": None, "sentences": []}))
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, obj, code=200):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/props":
                    self._json({"total_slots": outer.slots, "model_path": "fake.gguf", "build_info": "fake"})
                elif self.path == "/health":
                    self._json({"status": "ok"})
                else:
                    self._json({"error": "not found"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                if self.path == "/apply-template":
                    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in body["messages"])
                    self._json({"prompt": prompt})
                elif self.path == "/tokenize":
                    self._json({"tokens": list(range(count_words(body["content"])))})
                elif self.path == "/v1/chat/completions":
                    with outer.lock:
                        outer.requests.append(body)
                    prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in body["messages"])
                    text = outer.answer(body["messages"])
                    self._json({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": count_words(prompt), "completion_tokens": count_words(text),
                                          "total_tokens": 0}})
                else:
                    self._json({"error": "not found"}, 404)

        self.lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def root(self):
        return f"http://127.0.0.1:{self.port}"
