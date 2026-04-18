import csv
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from kafka import KafkaProducer


def getenv_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        linger_ms=50,
        acks="all",
        retries=5,
    )


def main() -> None:
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    topic = os.getenv("KAFKA_TOPIC", "transactions")
    dataset_path = os.getenv("PRODUCER_DATASET_PATH", "data/creditcard.csv")
    sleep_ms = getenv_int("PRODUCER_SLEEP_MS", 20)
    max_rows = getenv_int("PRODUCER_MAX_ROWS", 0)  # 0 = no limit

    p = Path(dataset_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Put creditcard.csv in ./data/creditcard.csv (repo root) "
            "or set PRODUCER_DATASET_PATH."
        )

    producer = build_producer(bootstrap_servers)

    sent = 0
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            payload = {
                "transaction_id": str(uuid.uuid4()),
                "event_time": utc_now_iso(),
                "Time": float(row["Time"]),
                "Amount": float(row["Amount"]),
                "Class": int(row.get("Class", "0")),
            }
            for i in range(1, 29):
                key = f"V{i}"
                payload[key] = float(row[key])

            producer.send(topic, payload)
            sent += 1

            if sent % 1000 == 0:
                producer.flush()
                print(f"Sent {sent} messages to topic={topic}")

            if max_rows > 0 and sent >= max_rows:
                break

            if sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)

    producer.flush()
    print(f"Done. Sent {sent} messages to topic={topic}")


if __name__ == "__main__":
    main()
