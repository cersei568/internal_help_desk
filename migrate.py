def run_query(query: str, params=(), return_dict=False):
    """Execute a query with better error handling"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute(query, params)
        results = c.fetchall()
        conn.commit()
        return results
    except sqlite3.OperationalError as e:
        print(f"Database error: {e}")
        print(f"Query: {query}")
        raise
    finally:
        conn.close()

def migrate_db():
    """Handle database migrations - runs synchronously before any queries"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    migrations_applied = []
    
    try:
        # Migrate kb_docs table
        c.execute("PRAGMA table_info(kb_docs)")
        kb_columns = [column[1] for column in c.fetchall()]
        
        if 'category' not in kb_columns:
            c.execute("ALTER TABLE kb_docs ADD COLUMN category TEXT DEFAULT 'General'")
            migrations_applied.append("Added 'category' to kb_docs")
        
        # Migrate tickets table
        c.execute("PRAGMA table_info(tickets)")
        ticket_columns = [column[1] for column in c.fetchall()]
        
        if 'resolution_notes' not in ticket_columns:
            c.execute("ALTER TABLE tickets ADD COLUMN resolution_notes TEXT DEFAULT ''")
            migrations_applied.append("Added 'resolution_notes' to tickets")
        
        # Create comments table if it doesn't exist
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='comments'")
        if not c.fetchone():
            c.execute('''
                CREATE TABLE comments (
                    id TEXT PRIMARY KEY,
                    ticket_id TEXT,
                    author TEXT,
                    comment TEXT,
                    created_at INTEGER,
                    FOREIGN KEY(ticket_id) REFERENCES tickets(id)
                )
            ''')
            migrations_applied.append("Created 'comments' table")
        
        conn.commit()
        
        # Only show toast if migrations were actually applied
        if migrations_applied:
            print("Migrations applied:", migrations_applied)
            
    except Exception as e:
        print(f"Migration error: {e}")
        conn.rollback()
        raise
    finally:
        conn.close()

def list_kb_docs():
    """Get all KB documents - with fallback for missing columns"""
    try:
        rows = run_query('SELECT id, title, content, category, created_at FROM kb_docs ORDER BY created_at DESC')
        cols = ["id","title","content","category","created_at"]
    except sqlite3.OperationalError:
        # Fallback if category column doesn't exist yet
        rows = run_query('SELECT id, title, content, created_at FROM kb_docs ORDER BY created_at DESC')
        cols = ["id","title","content","created_at"]
        # Add default category
        rows = [(*row[:3], 'General', row[3]) for row in rows]
        cols = ["id","title","content","category","created_at"]
    
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    if not df.empty:
        df['created_at_dt'] = pd.to_datetime(df['created_at'], unit='s')
    return df