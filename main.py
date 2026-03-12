import cv2 # type: ignore
import time
from database import DatabaseManager # type: ignore
from detector import FaceDetector # type: ignore
from registration import RegistrationManager, RegistrationState # type: ignore

class ArcFaceApp:
    def __init__(self):
        self.db = DatabaseManager()
        self.detector = FaceDetector()
        self.reg_manager = RegistrationManager(self.db, self.detector)
        self.is_registering = False
        self.user_name = ""

    def run(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open camera.")
            return

        print("Press 'r' to START registration.")
        print("Press 'q' to QUIT.")

        frame_count = 0
        process_every_n_frames = 3
        faces = []

        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # Flip frame for mirror view
            frame = cv2.flip(frame, 1)

            # Use the detector every N frames cache results otherwise
            if frame_count % process_every_n_frames == 0:
                faces = self.detector.detect(frame)
            
            frame_count += 1
            
            # Draw Faces and UI
            instruction = ""
            if self.is_registering:
                instruction = self.reg_manager.process_frame(frame, faces)
                if self.reg_manager.current_state == RegistrationState.DONE:
                    instruction = f"REGISTRATION DONE for {self.user_name}!"
                    # Reset registration state
                    self.is_registering = False
            else:
                instruction = "Press 'r' to register | 'q' to quit"

            # Draw detected faces
            for face in faces:
                b = face['bbox']
                cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 2)
                
                # Show simulated yaw
                cv2.putText(frame, f"Yaw: {int(face['pose']['yaw'])}", (int(b[0]), int(b[1])-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # Render Instruction Box
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (40, 40, 40), -1)
            cv2.putText(frame, instruction, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("ArcFace Project - Registration Mode", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                if not faces:
                    print("ERROR: No face detected. Please look at the camera before pressing 'r'.")
                    continue
                
                name = input("Enter name to register: ").strip()
                if not name:
                    continue
                
                # Preliminary check for duplicate
                existing_id = self.db.get_user_by_name(name)
                if existing_id:
                    print(f"WARNING: User '{name}' already exists. We will add new embeddings to this profile.")
                
                self.user_name = name
                self.reg_manager.start_registration(name)
                self.is_registering = True

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = ArcFaceApp()
    app.run()
