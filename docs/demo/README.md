# Demo Video

This folder documents the FraudeSentinel demo video.

## Local Video

The recorded demo video is versioned with Git LFS at:

```text
docs/demo/fraudesentinel-demo.mp4
```

The current video size is about `136 MB`.



## Demo Content

The video demonstrates the validated FraudeSentinel workflow:

```text
Kafka → Streamlit Dashboard → FastAPI → MLflow Model Registry → XGBoost → Fraud Alert
```

It shows:

- Kafka topic monitoring with Kafdrop;
- API `/health` and `/metrics`;
- MLflow production model versioning;
- live transaction scoring from Kafka;
- fraud alert detection in the dashboard;
- SHAP-based prediction explanations.

## Link

Demo video file:

```text
docs/demo/fraudesentinel-demo.mp4
```
