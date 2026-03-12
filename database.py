import sqlite3
import numpy as np # type: ignore
import os

class DatabaseManager:
    def __init__(self, db_path="data/faces.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            # Embeddings table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    pose TEXT, -- 'front', 'left', 'right'
                    embedding BLOB,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            conn.commit()

    def register_user(self, name):
        name = name.lower()
        existing_id = self.get_user_by_name(name)
        if existing_id:
            return existing_id
            
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (name) VALUES (?)", (name,))
            user_id = cursor.lastrowid
            conn.commit()
            return user_id

    def add_embedding(self, user_id, pose, embedding):
        # Convert embedding to blob
        embedding_blob = embedding.astype(np.float32).tobytes()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO embeddings (user_id, pose, embedding) VALUES (?, ?, ?)",
                (user_id, pose, embedding_blob)
            )
            conn.commit()

    def get_user_by_name(self, name):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM users WHERE name = ?", (name.lower(),))
            result = cursor.fetchone()
            return result[0] if result else None

    def get_all_embeddings(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT u.name, e.embedding 
                FROM users u 
                JOIN embeddings e ON u.id = e.user_id
            ''')
            results = cursor.fetchall()
            
            embeddings = []
            names = []
            for name, blob in results:
                names.append(name)
                embeddings.append(np.frombuffer(blob, dtype=np.float32))
            
            return names, np.array(embeddings) if embeddings else None

    def delete_user_by_name(self, name):
        user_id = self.get_user_by_name(name)
        if not user_id:
            return False
            
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Delete embeddings first
            cursor.execute("DELETE FROM embeddings WHERE user_id = ?", (user_id,))
            # Delete user
            cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
            conn.commit()
            return True

if __name__ == "__main__":
    db = DatabaseManager()
    print("Database initialized.")
