import cv2 # type: ignore
import time
import numpy as np # type: ignore
from database import DatabaseManager # type: ignore
from detector import FaceDetector # type: ignore

class FaceRecognizer:
    def __init__(self, db_manager, threshold=0.6):
        """
        threshold: Cosine similarity threshold for a match.
                  ArcFace typically works well with 0.5-0.7.
        """
        self.db = db_manager
        self.threshold = threshold
        self.known_names = []
        self.known_embeddings = None
        self.reload_database()

    def reload_database(self):
        """Fetch latest embeddings from DB"""
        names, embeddings = self.db.get_all_embeddings()
        if embeddings is not None:
            self.known_names = names
            self.known_embeddings = embeddings
            print(f"Recognizer loaded {len(self.known_names)} embeddings.")
        else:
            self.known_names = []
            self.known_embeddings = None
            print("Recognizer: No embeddings found in database.")

    def recognize(self, embedding):
        """
        Compare input embedding with known embeddings using cosine similarity.
        Since embeddings are normalized (see detector.py), cosine similarity 
        is simply the dot product.
        """
        if self.known_embeddings is None:
            return "Unknown", 0.0
            
        if self.known_embeddings.size == 0:
            return "Unknown", 0.0

        # Dot product for normalized vectors = cosine similarity
        try:
            similarities = np.dot(self.known_embeddings, embedding)
            
            # Ensure similarities is a 1D array
            if similarities.ndim == 0:
                similarities = np.array([similarities])
                
            best_match_idx = np.argmax(similarities)
            best_score = similarities[best_match_idx]
        except Exception as e:
            print(f"Recognizer Error: {e}")
            return "Unknown", 0.0

        if best_score >= self.threshold:
            return self.known_names[best_match_idx], float(best_score)
        else:
            return "Unknown", float(best_score)

class RecognitionApp:
    def __init__(self):
        self.db = DatabaseManager()
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer(self.db)
        
        # Performance settings
        self.process_every_n_frames = 3
        self.frame_count = 0
        self.faces = []

    def run(self):
        # Use CAP_DSHOW on Windows for faster and more reliable camera access
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

        print("--- Standalone Face Recognition Started ---")
        print("Press 'q' to QUIT.")

        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # Flip frame for mirror view
            frame = cv2.flip(frame, 1)

            # Process every N frames for better performance
            if self.frame_count % self.process_every_n_frames == 0:
                try:
                    self.faces = self.detector.detect(frame)
                    
                    # Perform recognition on detected faces
                    for face in self.faces:
                        if 'embedding' in face:
                            name, score = self.recognizer.recognize(face['embedding'])
                            face['name'] = name
                            face['score'] = score
                except Exception as e:
                    print(f"Detection/Recognition Error: {e}")
                    self.faces = []
            
            self.frame_count += 1
            
            # Draw results on the frame
            for face in self.faces:
                b = face['bbox']
                name = face.get('name', 'Unknown')
                score = face.get('score', 0.0)
                
                # Color code: Green for known, Red for unknown
                color = (0, 255, 0) if name != 'Unknown' else (0, 0, 255)
                
                # Draw Box
                cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), color, 2)
                
                # Draw Label (Name + Confidence)
                label = f"{name} ({score:.2f})"
                cv2.putText(frame, label, (int(b[0]), int(b[1])-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Show Yaw (Pose)
                yaw = int(face['pose']['yaw'])
                cv2.putText(frame, f"Yaw: {yaw}", (int(b[0]), int(b[3])+15), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # UI Header
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (30, 30, 30), -1)
            cv2.putText(frame, "Independent Recognition Mode | Press 'q' to Quit", (15, 27), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

            cv2.imshow("ArcFace - Standalone Recognition", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = RecognitionApp()
    app.run()
