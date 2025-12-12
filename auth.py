# auth.py
import hashlib
import pandas as pd
import os

USER_DB_PATH = os.path.join("data", "users.csv")
os.makedirs("data", exist_ok=True)

# ensure users file exists
if not os.path.exists(USER_DB_PATH):
    pd.DataFrame(columns=["username", "password_hash"]).to_csv(USER_DB_PATH, index=False)

def hash_password(password: str) -> str:
    """Return SHA256 hash of the password (hex)."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def register_user(username: str, password: str) -> bool:
    """Register user. Return True if success, False if username exists."""
    df = pd.read_csv(USER_DB_PATH)
    if username in df["username"].values:
        return False
    df2 = pd.DataFrame([[username, hash_password(password)]], columns=["username", "password_hash"])
    df2.to_csv(USER_DB_PATH, mode="a", header=False, index=False)
    return True

def validate_user(username: str, password: str) -> bool:
    """Validate username/password."""
    df = pd.read_csv(USER_DB_PATH)
    h = hash_password(password)
    return ((df["username"] == username) & (df["password_hash"] == h)).any()
