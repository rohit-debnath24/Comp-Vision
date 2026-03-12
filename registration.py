import cv2 # type: ignore
import time

class RegistrationState:
    FRONT = "Front"
    LEFT = "Turn Left"
    RIGHT = "Turn Right"
    DONE = "Done"

class RegistrationManager:
    def __init__(self, db_manager, detector):
        self.db = db_manager
        self.detector = detector
        self.current_state = RegistrationState.FRONT
        self.user_id = None
        self.user_name = ""
        self.embeddings_captured = {} # pose -> embedding
        self.last_capture_time = 0.0
        self.cooldown = 2.0 # seconds between captures

    def start_registration(self, name):
        self.user_name = name
        self.user_id = self.db.register_user(name)
        self.current_state = RegistrationState.FRONT
        self.embeddings_captured = {}

    def process_frame(self, frame, faces):
        """
        Guide user through poses.
        returns instructions string.
        """
        if self.current_state == RegistrationState.DONE:
            return "Registration Complete!"

        if not faces:
            return "No face detected"

        # Take the largest face
        face = max(faces, key=lambda x: (x['bbox'][2]-x['bbox'][0]) * (x['bbox'][3]-x['bbox'][1]))
        pose = face.get('pose', {'yaw': 0})
        yaw = pose['yaw']

        instruction = ""
        if self.current_state == RegistrationState.FRONT:
            instruction = "Look straight at the camera"
            if abs(yaw) < 5: # Threshold for frontal
                self._capture(face, "front")
                self.current_state = RegistrationState.LEFT
        
        elif self.current_state == RegistrationState.LEFT:
            instruction = "Slowly turn your head to the LEFT"
            if yaw > 25: # Threshold for left turn
                self._capture(face, "left")
                self.current_state = RegistrationState.RIGHT

        elif self.current_state == RegistrationState.RIGHT:
            instruction = "Slowly turn your head to the RIGHT"
            if yaw < -25: # Threshold for right turn
                self._capture(face, "right")
                self.current_state = RegistrationState.DONE

        return instruction

    def _capture(self, face, pose_name):
        curr_time = time.time()
        if curr_time - self.last_capture_time > self.cooldown:
            embedding = face['embedding']
            self.db.add_embedding(self.user_id, pose_name, embedding)
            self.embeddings_captured[pose_name] = True
            self.last_capture_time = curr_time
            print(f"Captured {pose_name} pose for UID {self.user_id}")
            return True
        return False

if __name__ == "__main__":
    print("Registration Manager initialized.")
