from database.database import Database

db = Database()

print("=" * 50)
print("Database initialized successfully!")
print("=" * 50)

created = db.add_user(
    username="admin",
    password="admin123",
    full_name="System Administrator",
    role="admin"
)

if created:
    print("✅ Admin user created.")
else:
    print("ℹ️ Admin user already exists.")

print("Total Users:", db.total_users())
print("Total Predictions:", db.total_predictions())

db.close()