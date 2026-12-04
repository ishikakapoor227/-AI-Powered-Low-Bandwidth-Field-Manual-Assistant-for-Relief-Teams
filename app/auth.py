"""Password hashing (PBKDF2, standard library) and JWT tokens.

The role is NEVER taken from the request or from the token. FastAPI reads the username from the token,
then loads the role from the database (see main.py: current_user).
"""
import base64
import datetime
import hashlib
import hmac
import os

import jwt

from . import config

ITERATIONS = 200_000


class AuthError(Exception):
    pass


def hash_password(password):
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return "pbkdf2$%d$%s$%s" % (ITERATIONS, base64.b64encode(salt).decode(), base64.b64encode(digest).decode())


def verify_password(password, stored):
    try:
        _, iters, salt_b64, digest_b64 = stored.split("$")
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iters))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_token(username, role):
    now = datetime.datetime.now(datetime.timezone.utc)
    payload = {"sub": username, "role": role, "iat": now,
               "exp": now + datetime.timedelta(hours=config.JWT_HOURS)}
    return jwt.encode(payload, config.JWT_SECRET, algorithm="HS256")


def decode_token(token):
    """Returns the username. The 'role' claim is informational only and is ignored by the server."""
    try:
        payload = jwt.decode(token, config.JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise AuthError("invalid or expired token")
    username = payload.get("sub")
    if not username:
        raise AuthError("token has no subject")
    return username
