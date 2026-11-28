"""Фейковый OpenAI-совместимый сервер для проверки LLM-цикла без ключа.

Запуск: python tests/fake_llm_server.py 8765
Отвечает по очереди: битый текст -> валидный JSON с экспериментами -> stop.
Последний запрос сохраняет в tests/last_llm_request.json — удобно смотреть, что видит LLM.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ANSWERS = [
    "Сейчас подумаю... без JSON",
    json.dumps({
        "analysis": "Фейковый анализ: основная ошибка в хвосте таргета и в отдельных сегментах.",
        "experiments": [
            {"hypothesis": "Индикаторы пропусков + log1p таргета", "expected": "-1 RMSE",
             "spec": {"extends_best": True, "features": [{"op": "missing_flags"}]}},
            {"hypothesis": "Битая операция — хост должен вернуть понятную ошибку", "expected": "ошибка",
             "spec": {"extends_best": True, "features": [{"op": "ratio", "pairs": [["no_such_col", "x"]]}]}},
            {"hypothesis": "custom-признак через transform(df)", "expected": "проверка custom",
             "spec": {"extends_best": True, "features": [{"op": "custom", "code": "import numpy as np\ndef transform(df):\n    num = df.select_dtypes('number')\n    df['row_nan_count'] = num.isna().sum(axis=1)\n    return df"}]}},
        ],
        "stop": False,
    }, ensure_ascii=False),
    json.dumps({"analysis": "Идеи исчерпаны", "experiments": [], "stop": True}, ensure_ascii=False),
]
# Два логических запроса с опытами позволяют проверить обе половины mixed.
MODE_ANSWERS = [
    ANSWERS[0],
    json.dumps({"experiments": [
        {"hypothesis": "Проверить min_child_samples=17", "spec": {"family": "lightgbm", "params": {"min_child_samples": 17}}},
        {"hypothesis": "Повторить исходную базу", "spec": {"family": "lightgbm"}},
    ]}, ensure_ascii=False),
    json.dumps({"experiments": [
        {"hypothesis": "Проверить num_leaves=19", "spec": {"family": "lightgbm", "params": {"num_leaves": 19}}},
        {"hypothesis": "Проверка схемы", "spec": {"family": "unknown"}},
    ]}, ensure_ascii=False),
    ANSWERS[-1],
]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(self.server.delay)
        if self.server.capture:
            with self.server.capture.open("a", encoding="utf-8") as f:
                f.write(json.dumps(body, ensure_ascii=False) + "\n")
        else:
            Path(__file__).with_name("last_llm_request.json").write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
        answer = self.server.answers[min(self.server.calls, len(self.server.answers) - 1)]
        self.server.calls += 1
        message = {"role": "assistant", "content": answer}
        if (body.get("reasoning") or {}).get("enabled"):
            message["reasoning"] = f"Фейковые рассуждения к ответу {self.server.calls}"
        payload = {"choices": [{"message": message, "finish_reason": "stop"}],
                   "usage": {"total_tokens": sum(len(m["content"]) for m in body["messages"]) // 3,
                             # грубый «фактический» размер, как его отдаёт провайдер: для сверки с оценкой агента
                             "prompt_tokens": sum(len(m["content"]) for m in body["messages"]) * 10 // 33}}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def make_server(port=0, delay=0, capture=None, mode_test=False):
    server = HTTPServer(("127.0.0.1", port), Handler)
    server.capture = capture
    server.answers = MODE_ANSWERS if mode_test else ANSWERS
    server.delay = delay
    server.calls = 0
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, default=8765, nargs="?")
    parser.add_argument("delay", type=float, default=0, nargs="?")
    parser.add_argument("--capture", type=Path, help="JSONL для всех полученных HTTP-запросов")
    parser.add_argument("--mode-test", action="store_true")
    args = parser.parse_args()
    with make_server(args.port, args.delay, args.capture, args.mode_test) as server:
        server.serve_forever()
