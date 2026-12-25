"""Security-hardened FastAPI banking demo.

The ledger is intentionally in-memory for deterministic demos and tests. Money is
stored as integer cents, all mutations are serialized with a threading lock, and
authentication uses PBKDF2-SHA256 PIN hashes plus short-lived HS256 bearer tokens.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, Literal, NoReturn

import jwt
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

load_dotenv()

APP_VERSION = "1.0.0"
PBKDF2_ALGORITHM = "pbkdf2_sha256"
PBKDF2_ITERATIONS = 600_000
JWT_ALGORITHM = "HS256"
JWT_ISSUER = "bank-app-fastapi"
MIN_JWT_SECRET_LENGTH = 32
DEFAULT_TOKEN_TTL_SECONDS = 900
MIN_TOKEN_TTL_SECONDS = 30
MAX_TOKEN_TTL_SECONDS = 3_600

CENT = Decimal("0.01")


def _load_jwt_secret() -> str:
    """Load the signing secret or generate an ephemeral development secret."""
    configured_secret = os.getenv("BANK_JWT_SECRET")
    if configured_secret is None or not configured_secret.strip():
        return secrets.token_urlsafe(48)
    if len(configured_secret) < MIN_JWT_SECRET_LENGTH:
        raise RuntimeError(
            f"BANK_JWT_SECRET must be at least {MIN_JWT_SECRET_LENGTH} characters long"
        )
    return configured_secret


def _load_token_ttl() -> int:
    raw_value = os.getenv("BANK_TOKEN_TTL_SECONDS")
    if raw_value is None:
        return DEFAULT_TOKEN_TTL_SECONDS
    try:
        ttl = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("BANK_TOKEN_TTL_SECONDS must be an integer") from exc
    if not MIN_TOKEN_TTL_SECONDS <= ttl <= MAX_TOKEN_TTL_SECONDS:
        raise RuntimeError(
            "BANK_TOKEN_TTL_SECONDS must be between "
            f"{MIN_TOKEN_TTL_SECONDS} and {MAX_TOKEN_TTL_SECONDS}"
        )
    return ttl


JWT_SECRET = _load_jwt_secret()
TOKEN_TTL_SECONDS = _load_token_ttl()


def _parse_pin_hash(encoded_hash: str) -> tuple[int, bytes, bytes] | None:
    """Parse the stored PBKDF2 hash format without exposing any hash material."""
    parts = encoded_hash.split("$")
    if len(parts) != 4 or parts[0] != PBKDF2_ALGORITHM:
        return None
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected_digest = bytes.fromhex(parts[3])
    except ValueError:
        return None
    if iterations < 100_000 or len(salt) < 8 or len(expected_digest) != 32:
        return None
    return iterations, salt, expected_digest


def hash_pin(pin: int, *, salt: bytes | None = None) -> str:
    """Return a salted PBKDF2-SHA256 hash suitable for account storage."""
    pin_salt = salt if salt is not None else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        str(pin).encode("utf-8"),
        pin_salt,
        PBKDF2_ITERATIONS,
    )
    return f"{PBKDF2_ALGORITHM}${PBKDF2_ITERATIONS}${pin_salt.hex()}${digest.hex()}"


def verify_pin(pin: int, encoded_hash: str) -> bool:
    """Verify a PIN against a stored hash using constant-time comparison."""
    parsed = _parse_pin_hash(encoded_hash)
    if parsed is None:
        return False
    iterations, salt, expected_digest = parsed
    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        str(pin).encode("utf-8"),
        salt,
        iterations,
        dklen=len(expected_digest),
    )
    return hmac.compare_digest(actual_digest, expected_digest)


# Seed PINs are stored only as salted PBKDF2 hashes. No plaintext PIN exists in source.
_DEFAULT_SEED_PIN_HASHES: dict[str, str] = {
    "mohsin": (
        "pbkdf2_sha256$600000$7e75e989d301b9fda2355b3c338ba9db$"
        "1d8f3a7feedcdd25cbd9b7fb4687e253266467306d8b6db387e674a420f70622"
    ),
    "ali": (
        "pbkdf2_sha256$600000$b9e85a97ad428b7ed543e3e946228e02$"
        "705101fce56b7a4ec4bf01d2f0ea54b472706558e39bc9b37bae673d0a2579f3"
    ),
    "hamza": (
        "pbkdf2_sha256$600000$34b824f55d02d4282b36b4488f03f446$"
        "06f4c987fc7be52d7021dd791e9b1380d18beb0409ef204c6d652b6a86c7c6a5"
    ),
}
_DUMMY_PIN_HASH = _DEFAULT_SEED_PIN_HASHES["mohsin"]


@dataclass(slots=True)
class UserAccount:
    """In-memory account record with the balance held as integer cents."""

    pin_hash: str
    balance_cents: int


def _seed_pin_hash(name: str) -> str:
    env_name = f"BANK_PIN_HASH_{name.upper()}"
    encoded_hash = os.getenv(env_name, _DEFAULT_SEED_PIN_HASHES[name])
    if _parse_pin_hash(encoded_hash) is None:
        raise RuntimeError(f"{env_name} must be a valid PBKDF2-SHA256 PIN hash")
    return encoded_hash


def _build_seed_users() -> dict[str, UserAccount]:
    return {
        "mohsin": UserAccount(pin_hash=_seed_pin_hash("mohsin"), balance_cents=500_000),
        "ali": UserAccount(pin_hash=_seed_pin_hash("ali"), balance_cents=300_000),
        "hamza": UserAccount(pin_hash=_seed_pin_hash("hamza"), balance_cents=1_000_000),
    }


_ledger_lock = threading.Lock()
users: dict[str, UserAccount] = _build_seed_users()


def _api_error(
    status_code: int,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> NoReturn:
    raise HTTPException(
        status_code=status_code,
        detail={"error": message},
        headers=headers,
    )


def _raise_unauthorized(message: str) -> NoReturn:
    _api_error(
        status.HTTP_401_UNAUTHORIZED,
        message,
        headers={"WWW-Authenticate": "Bearer"},
    )


def _cents_to_balance(cents: int) -> float:
    """Convert exact integer cents to a JSON-friendly balance value."""
    return float(Decimal(cents) / Decimal(100))


def _amount_to_cents(amount: Decimal) -> int:
    """Convert an already-validated positive money amount into integer cents."""
    if not amount.is_finite() or amount <= 0:
        _api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "Amount must be a positive finite number")
    try:
        normalized = amount.quantize(CENT)
    except InvalidOperation:
        _api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Amount supports at most 2 decimal places",
        )
    if normalized != amount:
        _api_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Amount supports at most 2 decimal places",
        )
    cents = int(normalized * 100)
    if cents <= 0:
        _api_error(status.HTTP_422_UNPROCESSABLE_CONTENT, "Amount must be at least 0.01")
    return cents


def _create_access_token(name: str) -> tuple[str, int]:
    issued_at = int(time.time())
    payload = {
        "sub": name,
        "iss": JWT_ISSUER,
        "iat": issued_at,
        "exp": issued_at + TOKEN_TTL_SECONDS,
        "jti": secrets.token_hex(12),
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)
    return token, TOKEN_TTL_SECONDS


bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="Short-lived bearer token issued by POST /authenticate.",
)


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    """Resolve the authenticated account name exclusively from a valid bearer token."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        _raise_unauthorized("Not authenticated")
    try:
        payload: dict[str, Any] = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            issuer=JWT_ISSUER,
            options={"require": ["exp", "iat", "iss", "sub"]},
        )
    except jwt.InvalidTokenError:
        _raise_unauthorized("Invalid or expired token")
    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        _raise_unauthorized("Invalid or expired token")
    with _ledger_lock:
        account_exists = subject in users
    if not account_exists:
        _raise_unauthorized("Invalid or expired token")
    return subject


Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
]
Pin = Annotated[int, Field(strict=True, ge=1000, le=9999)]
Money = Annotated[
    Decimal,
    Field(gt=0, max_digits=14, decimal_places=2, allow_inf_nan=False),
]


class StrictRequest(BaseModel):
    """Base request model that rejects unknown fields and coercion surprises."""

    model_config = ConfigDict(extra="forbid")


class AuthRequest(StrictRequest):
    name: Name
    pin_number: Pin


class DepositRequest(StrictRequest):
    amount: Money


class TransferRequest(StrictRequest):
    recipient_name: Name
    amount: Money


class RootResponse(BaseModel):
    message: str


class AuthResponse(BaseModel):
    name: str
    bank_balance: float
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class BalanceResponse(BaseModel):
    name: str
    bank_balance: float


class TransferResponse(BaseModel):
    message: str
    recipient_name: str
    sender_balance: float


app = FastAPI(
    title="Bank API",
    version=APP_VERSION,
    description=(
        "A security-hardened FastAPI banking demo with hashed PIN authentication, "
        "short-lived bearer tokens, exact integer-cent accounting, and an in-memory ledger."
    ),
)


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats so validation errors always serialize to JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return a JSON-safe 422 response even for raw NaN/Infinity JSON inputs."""
    encoded_errors = jsonable_encoder(exc.errors())
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": _json_safe(encoded_errors)},
    )


@app.get("/", response_model=RootResponse, tags=["health"], summary="Health check")
def read_root() -> RootResponse:
    return RootResponse(message="Bank API running")


@app.post(
    "/authenticate",
    response_model=AuthResponse,
    tags=["authentication"],
    summary="Authenticate and issue a bearer token",
)
def authenticate_user(auth_request: AuthRequest) -> AuthResponse:
    with _ledger_lock:
        account = users.get(auth_request.name)
        encoded_hash = account.pin_hash if account is not None else _DUMMY_PIN_HASH
        pin_matches = verify_pin(auth_request.pin_number, encoded_hash)
        if account is None or not pin_matches:
            _raise_unauthorized("Invalid Credentials")
        balance_cents = account.balance_cents
    token, expires_in = _create_access_token(auth_request.name)
    return AuthResponse(
        name=auth_request.name,
        bank_balance=_cents_to_balance(balance_cents),
        access_token=token,
        expires_in=expires_in,
    )


@app.post(
    "/deposit",
    response_model=BalanceResponse,
    tags=["banking"],
    summary="Deposit funds into the authenticated account",
)
def deposit_funds(
    deposit_request: DepositRequest,
    current_user: Annotated[str, Depends(get_current_user)],
) -> BalanceResponse:
    amount_cents = _amount_to_cents(deposit_request.amount)
    with _ledger_lock:
        account = users.get(current_user)
        if account is None:
            _raise_unauthorized("Invalid or expired token")
        account.balance_cents += amount_cents
        new_balance_cents = account.balance_cents
    return BalanceResponse(
        name=current_user,
        bank_balance=_cents_to_balance(new_balance_cents),
    )


@app.post(
    "/bank-transfer",
    response_model=TransferResponse,
    tags=["banking"],
    summary="Transfer funds from the authenticated sender to a recipient",
)
def bank_transfer(
    transfer_request: TransferRequest,
    current_user: Annotated[str, Depends(get_current_user)],
) -> TransferResponse:
    amount_cents = _amount_to_cents(transfer_request.amount)
    recipient_name = transfer_request.recipient_name
    if recipient_name == current_user:
        _api_error(status.HTTP_400_BAD_REQUEST, "Cannot transfer to self")
    with _ledger_lock:
        sender = users.get(current_user)
        if sender is None:
            _raise_unauthorized("Invalid or expired token")
        recipient = users.get(recipient_name)
        if recipient is None:
            _api_error(status.HTTP_404_NOT_FOUND, "Recipient not found")
        if sender.balance_cents < amount_cents:
            _api_error(status.HTTP_400_BAD_REQUEST, "Insufficient funds")
        sender.balance_cents -= amount_cents
        recipient.balance_cents += amount_cents
        sender_balance_cents = sender.balance_cents
    return TransferResponse(
        message="Transfer successful",
        recipient_name=recipient_name,
        sender_balance=_cents_to_balance(sender_balance_cents),
    )
