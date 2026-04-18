from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from uuid import uuid4
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st
from kafka import KafkaConsumer, TopicPartition


@dataclass(frozen=True)
class AppConfig:
    api_base_url: str
    kafka_broker: str
    kafka_topic: str
    kafka_group_id: str


def load_config() -> AppConfig:
    return AppConfig(
        api_base_url=os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/"),
        kafka_broker=os.getenv("KAFKA_BROKER", "127.0.0.1:9092"),
        kafka_topic=os.getenv("KAFKA_TOPIC", "transactions"),
        kafka_group_id=os.getenv("KAFKA_GROUP_ID", "fraudesentinel-dashboard"),
    )


def get_session() -> requests.Session:
    if "http_session" not in st.session_state:
        s = requests.Session()
        s.headers.update({"Content-Type": "application/json"})
        st.session_state["http_session"] = s
    return st.session_state["http_session"]


def get_consumer(cfg: AppConfig, *, from_beginning: bool, latest_window: int) -> KafkaConsumer:
    mode = "earliest" if from_beginning else "latest"
    if st.session_state.get("kafka_consumer_mode") == mode and "kafka_consumer" in st.session_state:
        return st.session_state["kafka_consumer"]

    # Mode changed (or first time): recreate consumer deterministically.
    safe_close_consumer()

    consumer = KafkaConsumer(
        bootstrap_servers=cfg.kafka_broker,
        enable_auto_commit=False,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        consumer_timeout_ms=1000,
        request_timeout_ms=30000,
        session_timeout_ms=10000,
        heartbeat_interval_ms=3000,
        max_poll_records=500,
    )

    # Fetch metadata and assign partitions explicitly to avoid "subscribe" delays.
    partitions = consumer.partitions_for_topic(cfg.kafka_topic)
    if partitions is None:
        consumer.poll(timeout_ms=1000)
        partitions = consumer.partitions_for_topic(cfg.kafka_topic) or {0}

    tps = [TopicPartition(cfg.kafka_topic, p) for p in sorted(partitions)]
    consumer.assign(tps)
    if from_beginning:
        consumer.seek_to_beginning(*tps)
    else:
        consumer.seek_to_end(*tps)
        for tp in tps:
            end_position = consumer.position(tp)
            consumer.seek(tp, max(0, end_position - latest_window))

    st.session_state["kafka_consumer"] = consumer
    st.session_state["kafka_consumer_mode"] = mode
    return consumer


def safe_close_consumer() -> None:
    consumer = st.session_state.pop("kafka_consumer", None)
    if consumer is not None:
        try:
            consumer.close(autocommit=True)
        except Exception:
            pass


def api_get(cfg: AppConfig, path: str) -> Dict[str, Any]:
    url = f"{cfg.api_base_url}{path}"
    r = get_session().get(url, timeout=15)
    r.raise_for_status()
    return r.json()


def api_predict(cfg: AppConfig, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{cfg.api_base_url}/predict"
    r = get_session().post(url, data=json.dumps(payload), timeout=20)
    r.raise_for_status()
    return r.json()


def build_gauge(score: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(score),
            number={"valueformat": ".4f"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": "#ef4444" if score >= threshold else "#22c55e"},
                "steps": [
                    {"range": [0, threshold], "color": "rgba(34,197,94,0.2)"},
                    {"range": [threshold, 1], "color": "rgba(239,68,68,0.2)"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": threshold},
            },
            title={"text": f"Fraud score (threshold {threshold:.2f})"},
        )
    )
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def normalize_tx(tx: Dict[str, Any]) -> Dict[str, Any]:
    # Keep only required model fields for the API payload.
    fields = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
    payload: Dict[str, Any] = {
        k: float(tx[k]) 
        for k in fields 
        if k in tx
    }
    if "transaction_id" in tx:
        payload["transaction_id"] = str(tx["transaction_id"])
    return payload


def fetch_kafka_messages(consumer: KafkaConsumer, max_messages: int) -> List[Dict[str, Any]]:
    # kafka-python consumer.poll returns {TopicPartition: [ConsumerRecord, ...]}
    polled = {}
    for _ in range(3):
        polled = consumer.poll(timeout_ms=1000, max_records=max_messages)
        if polled:
            break
        time.sleep(0.2)
    out: List[Dict[str, Any]] = []
    for tp, records in polled.items():
        for rec in records:
            try:
                out.append(rec.value)
            except Exception:
                continue
    return out


def ensure_state() -> None:
    st.session_state.setdefault("rows", [])  # list of dicts with tx + prediction
    st.session_state.setdefault("alerts", [])  # subset where label==1
    st.session_state.setdefault("counts", {"tx": 0, "fraud": 0})
    st.session_state.setdefault("last_score", 0.0)
    st.session_state.setdefault("last_shap", {})
    st.session_state.setdefault("last_error", "")


def main() -> None:
    st.set_page_config(page_title="FraudeSentinel Dashboard", layout="wide")
    ensure_state()

    cfg = load_config()
    model_health: Dict[str, Any] = {}
    model_threshold = 0.5
    try:
        model_health = api_get(cfg, "/health")
        model_threshold = float(model_health.get("threshold", model_threshold))
    except Exception:
        pass

    st.title("FraudeSentinel — Dashboard (Kafka → API → Alerts)")
    st.caption(f"Kafka: `{cfg.kafka_broker}` / topic `{cfg.kafka_topic}` | API: `{cfg.api_base_url}`")

    with st.sidebar:
        st.subheader("Controls")
        max_messages = st.slider("Messages per fetch", 1, 500, 50, 1)
        auto_refresh = st.toggle("Auto-refresh", value=False)
        refresh_seconds = st.slider("Refresh seconds", 1, 10, 2, 1)
        threshold = st.slider("Display alert threshold", 0.0, 1.0, model_threshold, 0.01)
        keep_rows = st.slider("Keep last N rows", 100, 5000, 1000, 100)
        keep_alerts = st.slider("Keep last N alerts", 50, 2000, 200, 50)
        from_beginning = st.toggle("Replay from beginning", value=False)
        top_n = st.slider("Top N", 5, 50, 10, 1)
        show_only_alerts = st.toggle("Show only alerts (score >= threshold)", value=False)

        col_a, col_b = st.columns(2)
        with col_a:
            do_fetch = st.button("Fetch now", use_container_width=True)
        with col_b:
            if st.button("Reset session", use_container_width=True):
                safe_close_consumer()
                st.session_state.clear()
                st.rerun()

        st.divider()
        st.subheader("Health")
        if model_health:
            st.info(model_health)
        if st.button("Check API /health", use_container_width=True):
            try:
                h = api_get(cfg, "/health")
                st.success(h)
            except Exception as e:
                st.error(str(e))

    # Fetch loop (single iteration per rerun). Run before rendering KPIs so they update immediately.
    status = st.empty()
    should_fetch = do_fetch or auto_refresh
    if should_fetch:
        try:
            consumer = get_consumer(cfg, from_beginning=from_beginning, latest_window=max_messages)
            messages = fetch_kafka_messages(consumer, max_messages=max_messages)

            new_rows = 0
            for msg in messages:
                payload = normalize_tx(msg)
                pred = api_predict(cfg, payload)
                score = float(pred["score"])
                label = int(pred["label"])
                shap_values = pred.get("shap_values") or {}
                api_threshold = float(pred.get("threshold", threshold))

                row = {
                    "ts": pd.Timestamp.utcnow().isoformat(),
                    "score": score,
                    "label": label,
                    "threshold": api_threshold,
                    **payload,
                }
                st.session_state["rows"].append(row)
                new_rows += 1

                st.session_state["last_score"] = score
                st.session_state["last_shap"] = shap_values
                st.session_state["counts"]["tx"] += 1
                if label == 1 or score >= threshold:
                    st.session_state["alerts"].append(row)
                    st.session_state["counts"]["fraud"] += 1

            # Trim
            st.session_state["rows"] = st.session_state["rows"][-keep_rows:]
            st.session_state["alerts"] = st.session_state["alerts"][-keep_alerts:]
            st.session_state["last_error"] = ""

            if new_rows == 0:
                status.info(
                    "No new Kafka messages. Producer may be idle. "
                    "Tip: toggle 'Replay from beginning' or run the producer."
                )
            else:
                status.success(f"Fetched {new_rows} message(s) and predicted via API.")
        except Exception as e:
            st.session_state["last_error"] = str(e)
            safe_close_consumer()
            status.error(st.session_state["last_error"])

    # Main layout
    left, right = st.columns([1.15, 0.85], gap="large")

    with right:
        st.subheader("Live score")
        st.plotly_chart(build_gauge(float(st.session_state["last_score"]), threshold), use_container_width=True)

        st.subheader("Counters")
        c = st.session_state["counts"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Transactions", c["tx"])
        k2.metric("Frauds (label=1)", c["fraud"])
        rate = (c["fraud"] / c["tx"]) if c["tx"] else 0.0
        k3.metric("Fraud rate", f"{rate*100:.3f}%")

        st.subheader("Model metrics")
        try:
            m = api_get(cfg, "/metrics")
            metrics = m.get("metrics", {})
            p1, p2, p3 = st.columns(3)
            p1.metric("AUC-ROC", f'{metrics.get("auc_roc", 0.0):.4f}')
            p2.metric("F1", f'{metrics.get("f1", 0.0):.4f}')
            p3.metric("Avg Precision", f'{metrics.get("avg_precision", 0.0):.4f}')
            p4, p5, p6 = st.columns(3)
            p4.metric("Precision", f'{metrics.get("precision", 0.0):.4f}')
            p5.metric("Recall", f'{metrics.get("recall", 0.0):.4f}')
            p6.metric("Threshold", f'{metrics.get("threshold", model_threshold):.2f}')
        except Exception as e:
            st.warning(f"Unable to load /metrics: {e}")

        st.subheader("Top SHAP (last tx)")
        shap_last = st.session_state.get("last_shap") or {}
        if not shap_last:
            st.info("No SHAP yet. Fetch messages to compute /predict SHAP values.")
        else:
            items = sorted(shap_last.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
            df_sh = pd.DataFrame(items, columns=["feature", "shap"])
            df_sh["sign"] = np.where(df_sh["shap"] >= 0, "positive", "negative")
            fig_sh = px.bar(
                df_sh,
                x="shap",
                y="feature",
                orientation="h",
                color="sign",
                color_discrete_map={"positive": "#ef4444", "negative": "#3b82f6"},
                labels={"shap": "SHAP value (margin)", "feature": "Feature"},
            )
            fig_sh.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
            st.plotly_chart(fig_sh, use_container_width=True)

    with left:
        st.subheader("Stream")
        if st.session_state["last_error"]:
            st.error(st.session_state["last_error"])

        rows_df = pd.DataFrame(st.session_state["rows"])
        alerts_df = pd.DataFrame(st.session_state["alerts"])

        # Score history (score vs timestamp)
        if not rows_df.empty:
            st.subheader("Score history")
            tmp = rows_df.copy()
            tmp["ts_dt"] = pd.to_datetime(tmp["ts"], utc=True, errors="coerce")
            tmp = tmp.dropna(subset=["ts_dt"])
            tmp["is_alert"] = tmp["score"] >= threshold

            fig = px.scatter(
                tmp,
                x="ts_dt",
                y="score",
                color="is_alert",
                color_discrete_map={False: "#3b82f6", True: "#ef4444"},
                labels={"ts_dt": "Timestamp", "score": "Fraud score", "is_alert": "Alert"},
            )
            fig.add_hline(y=threshold, line_dash="dot", line_color="black")
            fig.update_yaxes(range=[0, 1])
            fig.update_xaxes(tickformat="%H:%M:%S")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            # Histogram distribution of scores
            st.subheader("Score distribution")
            hist = tmp.copy()
            fig_h = px.histogram(
                hist,
                x="score",
                nbins=40,
                color="is_alert",
                color_discrete_map={False: "#22c55e", True: "#ef4444"},
                labels={"score": "Fraud score", "count": "Transactions"},
            )
            fig_h.add_vline(x=threshold, line_dash="dot", line_color="black")
            fig_h.update_xaxes(range=[0, 1])
            fig_h.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
            st.plotly_chart(fig_h, use_container_width=True)

        st.subheader("Recent transactions")
        st.dataframe(rows_df.tail(50), use_container_width=True, height=260)

        # Top N table + filter
        st.subheader("Top scores")
        if rows_df.empty:
            st.info("No transactions yet.")
        else:
            top_df = rows_df.copy()
            top_df["is_alert"] = top_df["score"] >= threshold
            if show_only_alerts:
                top_df = top_df[top_df["is_alert"]]

            top_df = top_df.sort_values("score", ascending=False).head(top_n)

            def _style_scores(s: pd.Series) -> List[str]:
                return [
                    "color: #ef4444; font-weight: 600" if v >= threshold else "color: #22c55e"
                    for v in s
                ]

            display_cols = [c for c in ["ts", "score", "label", "Time", "Amount"] if c in top_df.columns]
            styled = top_df[display_cols].style.apply(_style_scores, subset=["score"])
            st.dataframe(styled, use_container_width=True, height=240)

        st.subheader("Recent alerts")
        if alerts_df.empty:
            st.info("No alerts yet (label=1 or score >= threshold).")
        else:
            st.dataframe(alerts_df.tail(50), use_container_width=True, height=260)

        st.subheader("SHAP explanations")
        st.caption("SHAP values are exposed by the API and shown in the Top SHAP chart after fetching messages.")

    if auto_refresh:
        time.sleep(refresh_seconds)
        st.rerun()


if __name__ == "__main__":
    main()
