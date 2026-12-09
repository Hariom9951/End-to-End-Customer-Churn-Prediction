"""Load Telco Customer Churn data and optional model segments into PostgreSQL."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

from src.config import load_config, load_json, resolve_path, setup_logger
from src.ingest import clean_raw_dataframe

logger = setup_logger("churn_pipeline.sql_loader")


def get_pg_connection():
    """Create PostgreSQL connection using environment variables."""
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "telco_churn"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )


def apply_schema(conn, schema_path: Path) -> None:
    """Execute DDL statements from sql/schema.sql."""
    ddl = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(ddl)
    conn.commit()
    logger.info("Applied schema from %s", schema_path)


def load_csv_to_postgres(conn, csv_path: Path, load_segments: bool = True) -> None:
    """Populate customers, customer_services, and optionally customer_segments tables."""
    raw_df = pd.read_csv(csv_path)
    raw_df["customerID"] = raw_df["customerID"].astype(str).str.strip()
    cleaned = clean_raw_dataframe(raw_df, drop_customer_id=False, require_target=True)

    customer_rows = [
        (
            row.customerID,
            row.gender,
            int(row.SeniorCitizen),
            row.Partner,
            row.Dependents,
            int(row.tenure),
            row.Contract,
            row.PaperlessBilling,
            row.PaymentMethod,
            float(row.MonthlyCharges),
            None if pd.isna(row.TotalCharges) else float(row.TotalCharges),
            int(row.Churn),
        )
        for row in cleaned.itertuples(index=False)
    ]

    service_rows = [
        (
            row.customerID,
            row.PhoneService,
            row.MultipleLines,
            row.InternetService,
            row.OnlineSecurity,
            row.OnlineBackup,
            row.DeviceProtection,
            row.TechSupport,
            row.StreamingTV,
            row.StreamingMovies,
        )
        for row in cleaned.itertuples(index=False)
    ]

    with conn.cursor() as cur:
        execute_values(
            cur,
            """
            INSERT INTO customers (
                customer_id, gender, senior_citizen, partner, dependents,
                tenure, contract_type, paperless_billing, payment_method,
                monthly_charges, total_charges, churn
            ) VALUES %s
            ON CONFLICT (customer_id) DO NOTHING
            """,
            customer_rows,
        )
        execute_values(
            cur,
            """
            INSERT INTO customer_services (
                customer_id, phone_service, multiple_lines, internet_service,
                online_security, online_backup, device_protection, tech_support,
                streaming_tv, streaming_movies
            ) VALUES %s
            ON CONFLICT (customer_id) DO NOTHING
            """,
            service_rows,
        )

    conn.commit()
    logger.info("Inserted %d customers and service records.", len(customer_rows))

    if load_segments:
        cfg = load_config()
        seg_path = resolve_path(cfg["paths"]["segmentation_artifact"])
        pipe_path = resolve_path(cfg["paths"]["pipeline_artifact"])
        thresh_path = resolve_path(cfg["paths"]["threshold_artifact"])
        if seg_path.exists() and pipe_path.exists() and thresh_path.exists():
            seg_art = joblib.load(seg_path)
            churn_pipe = joblib.load(pipe_path)
            threshold = float(load_json(thresh_path)["selected_threshold"])

            feat_df = cleaned.drop(columns=["customerID", "Churn"])
            X_seg = seg_art["preprocessor"].transform(feat_df)
            clusters = seg_art["kmeans"].predict(X_seg)
            probs = churn_pipe.predict_proba(feat_df)[:, 1]
            preds = (probs >= threshold).astype(int)

            seg_rows = []
            for cid, cl, pr, pd_cls in zip(cleaned["customerID"], clusters, probs, preds):
                tier = "High" if pr >= threshold else ("Medium" if pr >= threshold * 0.6 else "Low")
                seg_rows.append(
                    (
                        str(cid),
                        int(cl),
                        str(seg_art["cluster_names"].get(int(cl), f"Cluster {cl}")),
                        round(float(pr), 4),
                        int(pd_cls),
                        tier,
                    )
                )

            with conn.cursor() as cur:
                execute_values(
                    cur,
                    """
                    INSERT INTO customer_segments (
                        customer_id, cluster_id, segment_name,
                        predicted_churn_prob, predicted_churn, risk_tier
                    ) VALUES %s
                    ON CONFLICT (customer_id) DO NOTHING
                    """,
                    seg_rows,
                )
            conn.commit()
            logger.info("Inserted %d customer segment/risk records.", len(seg_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Telco dataset into PostgreSQL.")
    parser.add_argument("--init-schema", action="store_true", help="Drop & recreate tables first.")
    parser.add_argument("--skip-segments", action="store_true", help="Skip scoring segments.")
    args = parser.parse_args()

    cfg = load_config()
    csv_path = resolve_path(cfg["paths"]["raw_data"])
    schema_path = resolve_path("sql/schema.sql")

    conn = get_pg_connection()
    try:
        if args.init_schema:
            apply_schema(conn, schema_path)
        load_csv_to_postgres(conn, csv_path, load_segments=not args.skip_segments)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
