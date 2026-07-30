import sys
from src.auth import generate_api_key, init_db
import sqlite3
from config import config

DB_PATH = config.BASE_DIR / "api_keys.db"

def print_help():
    print("API Key Management Tool")
    print("Usage:")
    print("  python manage_keys.py create <platform_name>  - Generates a new API key")
    print("  python manage_keys.py list                    - Lists all registered platforms and keys")
    print("  python manage_keys.py revoke <key>            - Deletes an API key")

def create_key(platform_name):
    key = generate_api_key(platform_name)
    print(f"Success! Generated new API key for '{platform_name}'.")
    print(f"API Key: {key}")
    print("Keep this key safe. It must be sent in the 'X-API-Key' header.")

def list_keys():
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, platform_name, key, created_at FROM api_keys")
    rows = cursor.fetchall()
    conn.close()
    
    if not rows:
        print("No API keys found.")
        return

    print(f"{'ID':<5} | {'Platform':<20} | {'API Key':<45} | {'Created At'}")
    print("-" * 100)
    for row in rows:
        print(f"{row[0]:<5} | {row[1]:<20} | {row[2]:<45} | {row[3]}")

def revoke_key(key_to_revoke):
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM api_keys WHERE key = ?", (key_to_revoke,))
    if cursor.rowcount > 0:
        print("API key successfully revoked.")
    else:
        print("API key not found.")
    conn.commit()
    conn.close()

def main():
    if len(sys.argv) < 2:
        print_help()
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "create":
        if len(sys.argv) < 3:
            print("Error: Missing platform name.")
            print_help()
            sys.exit(1)
        create_key(sys.argv[2])
    elif command == "list":
        list_keys()
    elif command == "revoke":
        if len(sys.argv) < 3:
            print("Error: Missing API key to revoke.")
            print_help()
            sys.exit(1)
        revoke_key(sys.argv[2])
    else:
        print_help()

if __name__ == "__main__":
    main()
