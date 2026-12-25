"""Contract, security, validation, precision, and concurrency tests for Bank API."""

from __future__ import annotations

import secrets
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

import main

BASE_BALANCES: dict[str, int] = {
    "mohsin": 500_000,
    "ali": 300_000,
    "hamza": 1_000_000,
}

# Tests inject an ephemeral PIN so no real demo PIN appears in test source.
TEST_PIN = 1000 + secrets.randbelow(9000)
WRONG_PIN = 1000 + ((TEST_PIN - 1000 + 1) % 9000)
TEST_PIN_HASH = main.hash_pin(TEST_PIN)
_TOKEN_CACHE: dict[str, str] = {}


def _reset_ledger() -> None:
    with main._ledger_lock:
        main.users.clear()
        main.users.update(
            {
                name: main.UserAccount(pin_hash=TEST_PIN_HASH, balance_cents=balance_cents)
                for name, balance_cents in BASE_BALANCES.items()
            }
        )


@pytest.fixture(autouse=True)
def reset_ledger() -> Iterator[None]:
    _reset_ledger()
    yield


@pytest.fixture
def client() -> TestClient:
    return TestClient(main.app, raise_server_exceptions=False)


def _auth_headers(client: TestClient, name: str = "ali") -> dict[str, str]:
    cached_token = _TOKEN_CACHE.get(name)
    if cached_token is None:
        response = client.post(
            "/authenticate",
            json={"name": name, "pin_number": TEST_PIN},
        )
        assert response.status_code == 200
        cached_token = response.json()["access_token"]
        _TOKEN_CACHE[name] = cached_token
    return {"Authorization": f"Bearer {cached_token}"}


def _make_token(
    subject: Any = "ali",
    *,
    secret: str | None = None,
    issuer: str = main.JWT_ISSUER,
    expires_delta: int = 900,
    include_subject: bool = True,
) -> str:
    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": issuer,
        "iat": now - max(0, -expires_delta) - 60 if expires_delta < 0 else now,
        "exp": now + expires_delta,
    }
    if include_subject:
        payload["sub"] = subject
    signing_secret = secret if secret is not None else main.JWT_SECRET
    return jwt.encode(payload, signing_secret, algorithm=main.JWT_ALGORITHM)


def _assert_state_unchanged() -> None:
    assert main.users["ali"].balance_cents == 300_000
    assert main.users["hamza"].balance_cents == 1_000_000


def test_root_health_check(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Bank API running"}


def test_openapi_schema_lists_all_endpoints(client: TestClient) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Bank API"
    assert schema["info"]["version"] == "1.0.0"
    assert set(schema["paths"]) == {"/", "/authenticate", "/deposit", "/bank-transfer"}
    assert "BearerAuth" in schema["components"]["securitySchemes"]


def test_swagger_docs_available(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "swagger-ui" in response.text


def test_seed_hashes_are_salted_and_not_plaintext() -> None:
    hashes = list(main._DEFAULT_SEED_PIN_HASHES.values())
    assert len(hashes) == 3
    assert len(set(hashes)) == 3
    for encoded_hash in hashes:
        assert encoded_hash.startswith("pbkdf2_sha256$600000$")
        assert str(TEST_PIN) not in encoded_hash
        assert len(encoded_hash.split("$")) == 4


def test_pin_verification_rejects_wrong_pin_and_malformed_hash() -> None:
    assert main.verify_pin(TEST_PIN, TEST_PIN_HASH) is True
    assert main.verify_pin(WRONG_PIN, TEST_PIN_HASH) is False
    assert main.verify_pin(TEST_PIN, "not-a-valid-hash") is False


def test_authenticate_issues_short_lived_bearer_token(client: TestClient) -> None:
    response = client.post(
        "/authenticate",
        json={"name": "mohsin", "pin_number": TEST_PIN},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "name",
        "bank_balance",
        "access_token",
        "token_type",
        "expires_in",
    }
    assert body["name"] == "mohsin"
    assert body["bank_balance"] == 5000.0
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == main.TOKEN_TTL_SECONDS
    assert "pin" not in response.text.lower()
    assert "hash" not in response.text.lower()

    claims = jwt.decode(
        body["access_token"],
        main.JWT_SECRET,
        algorithms=[main.JWT_ALGORITHM],
        issuer=main.JWT_ISSUER,
    )
    assert claims["sub"] == "mohsin"
    assert claims["exp"] - claims["iat"] == main.TOKEN_TTL_SECONDS
    assert isinstance(claims["jti"], str)


def test_authenticate_wrong_pin_returns_401(client: TestClient) -> None:
    response = client.post(
        "/authenticate",
        json={"name": "ali", "pin_number": WRONG_PIN},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"error": "Invalid Credentials"}}
    assert response.headers["www-authenticate"] == "Bearer"


def test_authenticate_unknown_user_returns_401(client: TestClient) -> None:
    response = client.post(
        "/authenticate",
        json={"name": "nobody", "pin_number": TEST_PIN},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"error": "Invalid Credentials"}}


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "ali"},
        {"name": "ali", "pin_number": str(TEST_PIN)},
        {"name": "ali", "pin_number": TEST_PIN + 0.5},
        {"name": "ali", "pin_number": True},
        {"name": "ali", "pin_number": 999},
        {"name": "ali", "pin_number": 10_000},
        {"name": "   ", "pin_number": TEST_PIN},
        {"name": "a" * 65, "pin_number": TEST_PIN},
        {"name": "ali", "pin_number": TEST_PIN, "role": "admin"},
    ],
)
def test_authenticate_validation_rejects_bad_payloads(
    client: TestClient,
    payload: dict[str, Any],
) -> None:
    response = client.post("/authenticate", json=payload)
    assert response.status_code == 422


def test_deposit_requires_bearer_token(client: TestClient) -> None:
    response = client.post("/deposit", json={"amount": 100})
    assert response.status_code == 401
    assert response.json() == {"detail": {"error": "Not authenticated"}}
    assert response.headers["www-authenticate"] == "Bearer"
    assert main.users["ali"].balance_cents == 300_000


@pytest.mark.parametrize(
    "authorization",
    [
        "Basic dXNlcjpwYXNz",
        "Bearer",
        "Bearer not-a-jwt",
    ],
)
def test_deposit_rejects_malformed_authorization_header(
    client: TestClient,
    authorization: str,
) -> None:
    response = client.post(
        "/deposit",
        json={"amount": 100},
        headers={"Authorization": authorization},
    )
    assert response.status_code == 401
    assert main.users["ali"].balance_cents == 300_000


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(_make_token(secret=secrets.token_urlsafe(32)), id="bad-signature"),
        pytest.param(_make_token(expires_delta=-60), id="expired"),
        pytest.param(_make_token(issuer="another-service"), id="wrong-issuer"),
        pytest.param(_make_token("nobody"), id="unknown-subject"),
        pytest.param(_make_token(include_subject=False), id="missing-subject"),
    ],
)
def test_deposit_rejects_invalid_token(client: TestClient, token: str) -> None:
    response = client.post(
        "/deposit",
        json={"amount": 100},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"error": "Invalid or expired token"}}
    assert main.users["ali"].balance_cents == 300_000


def test_bank_transfer_rejects_invalid_token(client: TestClient) -> None:
    token = _make_token(secret=secrets.token_urlsafe(32))
    response = client.post(
        "/bank-transfer",
        json={"recipient_name": "hamza", "amount": 50},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401
    _assert_state_unchanged()


def test_deposit_credits_authenticated_account_only(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/deposit",
        json={"amount": 100.25},
        headers=headers,
    )
    assert response.status_code == 200
    assert response.json() == {"name": "ali", "bank_balance": 3100.25}
    assert main.users["ali"].balance_cents == 310_025
    assert main.users["mohsin"].balance_cents == 500_000
    assert main.users["hamza"].balance_cents == 1_000_000


def test_deposit_uses_exact_decimal_cent_math(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    first = client.post("/deposit", json={"amount": 0.1}, headers=headers)
    second = client.post("/deposit", json={"amount": 0.2}, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["bank_balance"] == 3000.3
    assert main.users["ali"].balance_cents == 300_030


def test_deposit_rejects_extra_or_missing_fields(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    with_extra = client.post(
        "/deposit",
        json={"amount": 100, "name": "hamza"},
        headers=headers,
    )
    assert with_extra.status_code == 422
    missing = client.post("/deposit", json={}, headers=headers)
    assert missing.status_code == 422
    assert main.users["ali"].balance_cents == 300_000
    assert main.users["hamza"].balance_cents == 1_000_000


@pytest.mark.parametrize(
    "amount",
    [0, -1, -0.01, 0.001, 1.999, 99.999, "0", "-10", "0.001", "1000000000000.00"],
)
def test_deposit_rejects_invalid_amounts(client: TestClient, amount: object) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post("/deposit", json={"amount": amount}, headers=headers)
    assert response.status_code in (400, 422)
    assert main.users["ali"].balance_cents == 300_000


@pytest.mark.parametrize(
    "raw_body",
    [
        '{"amount": NaN}',
        '{"amount": Infinity}',
        '{"amount": -Infinity}',
        '{"amount": 1e999}',
    ],
)
def test_deposit_rejects_non_finite_json_without_corrupting_state(
    client: TestClient,
    raw_body: str,
) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/deposit",
        content=raw_body,
        headers={**headers, "Content-Type": "application/json"},
    )
    assert response.status_code in (400, 422)
    assert "detail" in response.json()
    assert main.users["ali"].balance_cents == 300_000


def test_deposit_rejects_amount_strings_that_are_not_numbers(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    for amount in ("NaN", "Infinity", "-Infinity", "not-money"):
        response = client.post("/deposit", json={"amount": amount}, headers=headers)
        assert response.status_code == 422
    assert main.users["ali"].balance_cents == 300_000


def test_token_for_removed_account_is_rejected(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    with main._ledger_lock:
        del main.users["ali"]
    response = client.post("/deposit", json={"amount": 10}, headers=headers)
    assert response.status_code == 401


def test_bank_transfer_moves_exact_cents_and_hides_recipient_balance(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/bank-transfer",
        json={"recipient_name": "hamza", "amount": 100.25},
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body == {
        "message": "Transfer successful",
        "recipient_name": "hamza",
        "sender_balance": 2899.75,
    }
    assert "recipient_balance" not in body
    assert main.users["ali"].balance_cents == 289_975
    assert main.users["hamza"].balance_cents == 1_010_025


def test_bank_transfer_decimal_precision(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    for amount in (0.1, 0.2):
        response = client.post(
            "/bank-transfer",
            json={"recipient_name": "hamza", "amount": amount},
            headers=headers,
        )
        assert response.status_code == 200
    assert main.users["ali"].balance_cents == 299_970
    assert main.users["hamza"].balance_cents == 1_000_030


def test_bank_transfer_rejects_self_transfer(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/bank-transfer",
        json={"recipient_name": "ali", "amount": 500},
        headers=headers,
    )
    assert response.status_code == 400
    assert response.json() == {"detail": {"error": "Cannot transfer to self"}}
    _assert_state_unchanged()


def test_bank_transfer_rejects_unknown_recipient(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/bank-transfer",
        json={"recipient_name": "nobody", "amount": 100},
        headers=headers,
    )
    assert response.status_code == 404
    assert response.json() == {"detail": {"error": "Recipient not found"}}
    _assert_state_unchanged()


def test_bank_transfer_rejects_insufficient_funds(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/bank-transfer",
        json={"recipient_name": "hamza", "amount": 3000.01},
        headers=headers,
    )
    assert response.status_code == 400
    assert response.json() == {"detail": {"error": "Insufficient funds"}}
    _assert_state_unchanged()


@pytest.mark.parametrize(
    "extra_body",
    [
        {"sender_name": "ali"},
        {"sender_pin": TEST_PIN},
        {"sender_name": "hamza", "sender_pin": TEST_PIN},
        {"role": "admin"},
    ],
)
def test_bank_transfer_ignores_trust_of_client_supplied_sender_fields(
    client: TestClient,
    extra_body: dict[str, Any],
) -> None:
    headers = _auth_headers(client, "ali")
    payload = {"recipient_name": "hamza", "amount": 100, **extra_body}
    response = client.post("/bank-transfer", json=payload, headers=headers)
    assert response.status_code == 422
    _assert_state_unchanged()


@pytest.mark.parametrize("amount", [0, -5, 0.001, "NaN", "Infinity", "not-money"])
def test_bank_transfer_rejects_invalid_amounts(client: TestClient, amount: object) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/bank-transfer",
        json={"recipient_name": "hamza", "amount": amount},
        headers=headers,
    )
    assert response.status_code in (400, 422)
    _assert_state_unchanged()


@pytest.mark.parametrize(
    "raw_body",
    [
        '{"recipient_name":"hamza","amount":NaN}',
        '{"recipient_name":"hamza","amount":Infinity}',
        '{"recipient_name":"hamza","amount":1e999}',
    ],
)
def test_bank_transfer_rejects_non_finite_json_without_corrupting_state(
    client: TestClient,
    raw_body: str,
) -> None:
    headers = _auth_headers(client, "ali")
    response = client.post(
        "/bank-transfer",
        content=raw_body,
        headers={**headers, "Content-Type": "application/json"},
    )
    assert response.status_code in (400, 422)
    assert "detail" in response.json()
    _assert_state_unchanged()


def test_concurrent_deposits_are_serialized_without_lost_updates(client: TestClient) -> None:
    headers = _auth_headers(client, "ali")

    def deposit_once(_: int) -> int:
        with TestClient(main.app, raise_server_exceptions=False) as worker_client:
            response = worker_client.post(
                "/deposit",
                json={"amount": 0.01},
                headers=headers,
            )
            return response.status_code

    with ThreadPoolExecutor(max_workers=8) as executor:
        statuses = list(executor.map(deposit_once, range(40)))

    assert statuses == [200] * 40
    assert main.users["ali"].balance_cents == 300_000 + (40 * 1)
    assert main.users["hamza"].balance_cents == 1_000_000
