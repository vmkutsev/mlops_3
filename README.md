# rubert-mini-frida inference optimization


## 1) Установка

```bash
pip install -r requirements.txt
```

## 2) Конвертация модели в ONNX

```bash
python scripts/export_onnx.py
```

После этого файл `models/rubert-mini-frida.onnx` будет готов.

## 3) Запуск сервисов

Базовый:

```bash
uvicorn app.service_baseline:app --host 127.0.0.1 --port 8000
```

ONNX:

```bash
uvicorn app.service_onnx:app --host 127.0.0.1 --port 8001
```

ONNX + динамический батчинг:

```bash
uvicorn app.service_onnx_dynamic:app --host 127.0.0.1 --port 8002
```

## 4) Пример запроса

```bash
curl -X POST http://127.0.0.1:8000/embed ^
  -H "Content-Type: application/json" ^
  -d "{\"texts\": [\"categorize: тестовая строка\"]}"
```

## 5) Бенчмарки

Скрипт автоматически поднимает сервисы, прогоняет нагрузку и пишет метрики в `benchmarks/results.json`.

```bash
python benchmarks/run_benchmarks.py --requests 400 --concurrency 32 --warmup 30
```

Смотрятся:

- latency (`mean`, `p50`, `p95`);
- throughput (RPS);
- ресурсы процесса сервиса (`CPU avg`, `RSS peak`).
