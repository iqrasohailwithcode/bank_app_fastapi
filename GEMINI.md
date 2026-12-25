# Project Guidance

- Python 3.11 + FastAPI + Pydantic v2; every endpoint returns JSON.
- The ledger is intentionally in-memory and guarded by `threading.Lock`.
- Store balances as integer cents; never use binary floats for money arithmetic.
- Store PINs only as salted PBKDF2-SHA256 hashes.
- `POST /authenticate` issues a short-lived HS256 bearer token; `/deposit` and `/bank-transfer` derive the actor only from that token.
- Reject non-finite, non-positive, over-precision, and self-transfer requests before mutating state.
- Before committing, run the hygiene gate, Ruff lint/format checks, Mypy, and Pytest.
