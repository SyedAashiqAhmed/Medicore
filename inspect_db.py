import sqlite3
import pandas as pd
import sys

DB_PATH = "medcore.db"

def inspect():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        print(f"\n--- Database Connected: {DB_PATH} ---")
        print("Tables found:")
        for t in tables:
            print(f"- {t[0]}")
            
        while True:
            print("\n" + "="*50)
            query = input("\nEnter SQL query (or 'q' to quit, 'tables' to list tables): ").strip()
            
            if query.lower() == 'q':
                break
            
            if query.lower() == 'tables':
                for t in tables:
                    print(f"- {t[0]}")
                continue
                
            if not query:
                continue
                
            try:
                # Use pandas for nice formatting
                df = pd.read_sql_query(query, conn)
                if df.empty:
                    print("Query returned no results.")
                else:
                    print("\nResults:")
                    print(df.to_string(index=False))
                    print(f"\n[Rows: {len(df)}]")
            except Exception as e:
                print(f"Error executing query: {e}")
                
        conn.close()
        print("Database connection closed.")
        
    except Exception as e:
        print(f"Failed to connect to database: {e}")

if __name__ == "__main__":
    inspect()
