-- PostgreSQL-compatible normalized schema for Telco Customer Churn Analytics

DROP TABLE IF EXISTS customer_segments CASCADE;
DROP TABLE IF EXISTS customer_services CASCADE;
DROP TABLE IF EXISTS customers CASCADE;

CREATE TABLE customers (
    customer_id VARCHAR(20) PRIMARY KEY,
    gender VARCHAR(10) NOT NULL CHECK (gender IN ('Female', 'Male')),
    senior_citizen SMALLINT NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner VARCHAR(5) NOT NULL CHECK (partner IN ('Yes', 'No')),
    dependents VARCHAR(5) NOT NULL CHECK (dependents IN ('Yes', 'No')),
    tenure INTEGER NOT NULL CHECK (tenure >= 0),
    contract_type VARCHAR(20) NOT NULL CHECK (contract_type IN ('Month-to-month', 'One year', 'Two year')),
    paperless_billing VARCHAR(5) NOT NULL CHECK (paperless_billing IN ('Yes', 'No')),
    payment_method VARCHAR(40) NOT NULL,
    monthly_charges NUMERIC(10, 2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges NUMERIC(12, 2) CHECK (total_charges >= 0),
    churn SMALLINT NOT NULL CHECK (churn IN (0, 1)),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE customer_services (
    customer_id VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service VARCHAR(5) NOT NULL,
    multiple_lines VARCHAR(25) NOT NULL,
    internet_service VARCHAR(20) NOT NULL,
    online_security VARCHAR(25) NOT NULL,
    online_backup VARCHAR(25) NOT NULL,
    device_protection VARCHAR(25) NOT NULL,
    tech_support VARCHAR(25) NOT NULL,
    streaming_tv VARCHAR(25) NOT NULL,
    streaming_movies VARCHAR(25) NOT NULL
);

CREATE TABLE customer_segments (
    customer_id VARCHAR(20) PRIMARY KEY REFERENCES customers(customer_id) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL,
    segment_name VARCHAR(60) NOT NULL,
    predicted_churn_prob NUMERIC(6, 4),
    predicted_churn SMALLINT CHECK (predicted_churn IN (0, 1)),
    risk_tier VARCHAR(20),
    scored_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_customers_contract ON customers(contract_type);
CREATE INDEX idx_customers_churn ON customers(churn);
CREATE INDEX idx_customers_tenure ON customers(tenure);
CREATE INDEX idx_services_internet ON customer_services(internet_service);
CREATE INDEX idx_segments_cluster ON customer_segments(cluster_id);
