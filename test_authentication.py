from utils.authentication import (
    register_user,
    authenticate
)

print("=" * 50)
print("Authentication Test")
print("=" * 50)

created = register_user(
    username="john",
    password="password123",
    full_name="John Doe"
)

if created:
    print("✅ User created successfully")
else:
    print("ℹ️ User already exists")

user = authenticate(
    "john",
    "password123"
)

if user:
    print("✅ Login successful")
    print("Username:", user["username"])
    print("Role:", user["role"])
else:
    print("❌ Login failed")