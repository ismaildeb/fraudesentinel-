DO
$$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'airflow') THEN
    CREATE DATABASE airflow;
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'hive_metastore') THEN
    CREATE DATABASE hive_metastore;
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'mlflow') THEN
    CREATE DATABASE mlflow;
  END IF;
END
$$;

