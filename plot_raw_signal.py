import sqlite3
import numpy as np # type: ignore
import matplotlib.pyplot as plt # type: ignore
import os
import sys

def plot_raw_embeddings(db_path="data/faces.db", target_name=None):
    if not os.path.exists(db_path):
        print(f"Error: {db_path} not found.")
        return

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    if target_name:
        query = """
            SELECT u.name, e.pose, e.embedding
            FROM users u
            JOIN embeddings e ON u.id = e.user_id
            WHERE u.name = ?
            ORDER BY u.id ASC, e.id ASC
        """
        cursor.execute(query, (target_name,))
    else:
        query = """
            SELECT u.name, e.pose, e.embedding
            FROM users u
            JOIN embeddings e ON u.id = e.user_id
            ORDER BY u.id ASC, e.id ASC
        """
        cursor.execute(query)
        
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        print("No embeddings found in the database.")
        return

    data = []
    for name, pose, blob in rows:
        vec = np.frombuffer(blob, dtype=np.float32).tolist()
        data.append({
            "name": name,
            "pose": pose,
            "embedding": vec
        })

    # Create subplots for each embedding record
    num_embeddings = len(data)
    fig, axes = plt.subplots(num_embeddings, 1, figsize=(15, 4 * num_embeddings), sharex=True)
    
    if num_embeddings == 1:
        axes = [axes]

    print(f"Plotting 512 points for {num_embeddings} embedding vectors...")

    for i, item in enumerate(data):
        name = item["name"]
        pose = item["pose"]
        vec = np.array(item["embedding"])
        
        ax = axes[i]
        indices = np.arange(len(vec))
        
        # Plot the 512 points as a line/signal
        ax.plot(indices, vec, label=f"{name} ({pose})", linewidth=1, color='blue', alpha=0.7)
        ax.fill_between(indices, vec, alpha=0.1, color='blue')
        
        ax.set_title(f"Face Signature: {name} - Pose: {pose}", fontsize=14)
        ax.set_ylabel("Value")
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend()

    plt.xlabel("Embedding Dimension (0-511)")
    plt.tight_layout()
    
    save_path = "raw_embeddings_signal.png"
    plt.savefig(save_path)
    print(f"Raw signal plot saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    plot_raw_embeddings(target_name=target)
