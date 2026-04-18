USE fraud_dw;

-- 1) Volume global
SELECT COUNT(*) AS total_transactions
FROM transactions_parquet;

-- 2) Fraudes detectees (sur la colonne Class historique)
SELECT
  SUM(CASE WHEN `Class` = 1 THEN 1 ELSE 0 END) AS fraud_count,
  ROUND(100.0 * SUM(CASE WHEN `Class` = 1 THEN 1 ELSE 0 END) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions_parquet;

-- 3) Top heures de fraude
SELECT
  hour_of_day,
  COUNT(*) AS fraud_tx
FROM transactions_parquet
WHERE `Class` = 1
GROUP BY hour_of_day
ORDER BY fraud_tx DESC
LIMIT 10;

