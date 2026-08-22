"""
=========================================================
Authentication Module
Egg Quality Assessment System
=========================================================
"""

import bcrypt
from database.database import Database


db = Database()


def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    hashed = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    )
    return hashed.decode("utf-8")


def verify_password(password: str, hashed_password: str) -> bool:
    """Verify a password against a bcrypt hash."""
    return bcrypt.checkpw(
        password.encode("utf-8"),
        hashed_password.encode("utf-8")
    )


def register_user(
    username: str,
    password: str,
    full_name: str = "",
    role: str = "user"
) -> bool:
    """Register a new user."""

    if db.get_user(username):
        return False

    hashed = hash_password(password)

    return db.add_user(
        username=username,
        password=hashed,
        full_name=full_name,
        role=role
    )


def authenticate(username: str, password: str):
    """Authenticate a user."""

    user = db.get_user(username)

    if user is None:
        return None

    if verify_password(password, user["password"]):
        return user

    return None


def get_user_role(username: str):

    user = db.get_user(username)

    if user:
        return user["role"]

    return None