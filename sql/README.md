# PostgreSQL Analytics Setup

## 1. Start PostgreSQL Locally

Using Docker:
```bash
docker run -d \
  --name telco-postgres \
  -e POSTGRES_DB=telco_churn \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  postgres:16-alpine
```

Or enable the `postgres` profile in `docker-compose.yml`:
```bash
docker compose --profile analytics up -d postgres
```

## 2. Configure Environment Variables

Set variables (or copy `.env.example` to `.env`):
```bash
export POSTGRES_HOST=localhost
export POSTGRES_PORT=5432
export POSTGRES_DB=telco_churn
export POSTGRES_USER=postgres
export POSTGRES_PASSWORD=postgres
```

## 3. Initialize Schema and Load Dataset

```bash
python -m sql.load_data --init-schema
```

## 4. Run Analytical Queries

```bash
psql -h localhost -U postgres -d telco_churn -f sql/analytics.sql
```
