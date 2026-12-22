"""Hand Tracker Module using MediaPipe Tasks HandLandmarker.

Tracks both left and right hands, draws landmarks and skeleton connections
over the hand with handedness labels.
"""

import cv2
import numpy as np
from typing import Optional, List, Tuple

from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, HandLandmarksConnections
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark


# Color constants (BGR for OpenCV)
WHITE = (224, 224, 224)
BLACK = (0, 0, 0)
RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)

# Hand-specific colors
LEFT_HAND_COLOR = GREEN      # Green for left hand
RIGHT_HAND_COLOR = BLUE      # Blue for right hand
LEFT_CONNECTION_COLOR = YELLOW
RIGHT_CONNECTION_COLOR = CYAN


def normalized_to_pixel(normalized_x: float, normalized_y: float,
                         image_width: int, image_height: int) -> Optional[Tuple[int, int]]:
    """Convert normalized coordinates (0-1) to pixel coordinates."""
    if not (0 <= normalized_x <= 1 and 0 <= normalized_y <= 1):
        return None
    x_px = min(int(normalized_x * image_width), image_width - 1)
    y_px = min(int(normalized_y * image_height), image_height - 1)
    return (x_px, y_px)


class HandTracker:
    """Hand tracker using MediaPipe Tasks HandLandmarker.

    Detects and tracks both left and right hands, drawing landmarks
    and skeleton connections with handedness labels.
    """

    def __init__(
        self,
        model_path: str = "hand_landmarker.task",
        num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        running_mode: VisionTaskRunningMode = VisionTaskRunningMode.VIDEO,
    ):
        """Initialize the hand tracker.

        Args:
            model_path: Path to the hand_landmarker.task model file.
            num_hands: Maximum number of hands to detect (1 or 2).
            min_detection_confidence: Minimum confidence for hand detection.
            min_presence_confidence: Minimum confidence for hand presence.
            min_tracking_confidence: Minimum confidence for hand tracking.
            running_mode: IMAGE, VIDEO, or LIVE_STREAM mode.
        """
        self.model_path = model_path
        self.num_hands = num_hands
        self.running_mode = running_mode

        # Build options
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.landmarker = HandLandmarker.create_from_options(options)

        # Get connection list for drawing
        self.connections = [
            (c.start, c.end)
            for c in HandLandmarksConnections.HAND_CONNECTIONS
        ]

        # Landmark drawing specs per hand
        self.landmark_spec = {
            "left": {
                "color": LEFT_HAND_COLOR,
                "thickness": 2,
                "circle_radius": 4,
            },
            "right": {
                "color": RIGHT_HAND_COLOR,
                "thickness": 2,
                "circle_radius": 4,
            },
        }

        self.connection_spec = {
            "left": {
                "color": LEFT_CONNECTION_COLOR,
                "thickness": 2,
            },
            "right": {
                "color": RIGHT_CONNECTION_COLOR,
                "thickness": 2,
            },
        }

    def detect(self, image: np.ndarray, timestamp_ms: int = 0):
        """Run hand detection on an image.

        Args:
            image: BGR numpy array (OpenCV format).
            timestamp_ms: Timestamp in milliseconds (required for VIDEO mode).

        Returns:
            HandLandmarkerResult with handedness, landmarks, and world landmarks.
        """
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        from mediapipe.tasks.python.vision.core import image as image_lib
        mp_image = image_lib.Image(image_format=image_lib.ImageFormat.SRGB, data=rgb_image)

        if self.running_mode == VisionTaskRunningMode.VIDEO:
            return self.landmarker.detect_for_video(mp_image, timestamp_ms)
        elif self.running_mode == VisionTaskRunningMode.IMAGE:
            return self.landmarker.detect(mp_image)
        else:
            raise ValueError(f"Unsupported running mode: {self.running_mode}")

    def draw_landmarks(
        self,
        image: np.ndarray,
        landmarks: List[NormalizedLandmark],
        handedness_label: str,
    ) -> np.ndarray:
        """Draw landmarks and connections for a single hand.

        Args:
            image: BGR image to draw on (modified in place).
            landmarks: List of 21 NormalizedLandmark objects.
            handedness_label: "Left" or "Right".

        Returns:
            The modified image.
        """
        h, w = image.shape[:2]
        hand_key = handedness_label.lower()

        # Get drawing specs
        lm_spec = self.landmark_spec.get(hand_key, self.landmark_spec["right"])
        conn_spec = self.connection_spec.get(hand_key, self.connection_spec["right"])

        # Convert landmarks to pixel coordinates
        pixel_coords = {}
        for idx, landmark in enumerate(landmarks):
            # Skip low visibility/presence landmarks
            if landmark.visibility is not None and landmark.visibility < 0.5:
                continue
            if landmark.presence is not None and landmark.presence < 0.5:
                continue
            # Skip if coordinates are None
            if landmark.x is None or landmark.y is None:
                continue

            px = normalized_to_pixel(landmark.x, landmark.y, w, h)
            if px:
                pixel_coords[idx] = px

        # Draw connections first (so landmarks appear on top)
        for start_idx, end_idx in self.connections:
            if start_idx in pixel_coords and end_idx in pixel_coords:
                cv2.line(
                    image,
                    pixel_coords[start_idx],
                    pixel_coords[end_idx],
                    conn_spec["color"],
                    conn_spec["thickness"],
                )

        # Draw landmarks
        for idx, (x, y) in pixel_coords.items():
            # White border for visibility
            border_radius = max(lm_spec["circle_radius"] + 1, int(lm_spec["circle_radius"] * 1.2))
            cv2.circle(image, (x, y), border_radius, WHITE, lm_spec["thickness"])
            # Filled landmark
            cv2.circle(image, (x, y), lm_spec["circle_radius"], lm_spec["color"], -1)

        return image

    def draw_handedness_label(
        self,
        image: np.ndarray,
        landmarks: List[NormalizedLandmark],
        handedness_label: str,
        score: float,
    ) -> np.ndarray:
        """Draw handedness label (Left/Right) near the wrist.

        Args:
            image: BGR image to draw on.
            landmarks: List of 21 landmarks.
            handedness_label: "Left" or "Right".
            score: Confidence score for handedness classification.

        Returns:
            The modified image.
        """
        if not landmarks:
            return image

        h, w = image.shape[:2]
        hand_key = handedness_label.lower()

        # Use wrist (landmark 0) as anchor
        wrist = landmarks[0]
        if wrist.x is None or wrist.y is None:
            return image
        px = normalized_to_pixel(wrist.x, wrist.y, w, h)
        if not px:
            return image

        x, y = px

        # Color based on handedness
        color = LEFT_HAND_COLOR if hand_key == "left" else RIGHT_HAND_COLOR

        # Draw label background
        label = f"{handedness_label} ({score:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

        # Position above wrist
        bg_x1 = x - text_w // 2 - 5
        bg_y1 = y - text_h - 15
        bg_x2 = x + text_w // 2 + 5
        bg_y2 = y - 10

        cv2.rectangle(image, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.putText(
            image, label, (x - text_w // 2, y - 15),
            font, font_scale, WHITE, thickness, cv2.LINE_AA
        )

        return image

    def draw_results(
        self,
        image: np.ndarray,
        result,
        timestamp_ms: int = 0,
    ) -> np.ndarray:
        """Draw all detection results on the image.

        Args:
            image: BGR image to draw on.
            result: HandLandmarkerResult from detect().
            timestamp_ms: Current timestamp (for display).

        Returns:
            Annotated image.
        """
        annotated = image.copy()

        if not result.hand_landmarks:
            return annotated

        # Process each detected hand
        for _i, (hand_landmarks, handedness_list) in enumerate(
            zip(result.hand_landmarks, result.handedness)
        ):
            # Get handedness (first category)
            if handedness_list:
                handedness = handedness_list[0]
                label = handedness.category_name or handedness.display_name or "Unknown"
                score = handedness.score
            else:
                label = "Unknown"
                score = 0.0

            # Draw landmarks and connections
            self.draw_landmarks(annotated, hand_landmarks, label)

            # Draw handedness label
            self.draw_handedness_label(annotated, hand_landmarks, label, score)

        # Draw timestamp
        if timestamp_ms > 0:
            cv2.putText(
                annotated,
                f"Time: {timestamp_ms}ms",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                WHITE,
                2,
                cv2.LINE_AA,
            )

        # Draw hand count
        cv2.putText(
            annotated,
            f"Hands: {len(result.hand_landmarks)}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            WHITE,
            2,
            cv2.LINE_AA,
        )

        return annotated

    def close(self):
        """Release resources."""
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb):
        self.close()


def run_webcam_tracker(
    model_path: str = "hand_landmarker.task",
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    num_hands: int = 2,
):
    """Run hand tracking on webcam feed.

    Args:
        model_path: Path to hand_landmarker.task.
        camera_index: Camera device index.
        width: Frame width.
        height: Frame height.
        num_hands: Maximum hands to track.
    """
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_index}")
        return

    print("Starting hand tracker... Press 'q' to quit.")

    with HandTracker(
        model_path=model_path,
        num_hands=num_hands,
        running_mode=VisionTaskRunningMode.VIDEO,
    ) as tracker:
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)

            # Get timestamp
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms == 0:
                timestamp_ms = frame_count * 33  # ~30 FPS fallback

            # Detect hands
            result = tracker.detect(frame, timestamp_ms)

            # Draw results
            annotated = tracker.draw_results(frame, result, timestamp_ms)

            # Show
            cv2.imshow("Hand Tracker", annotated)

            # Handle key press
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                # Save screenshot
                cv2.imwrite(f"hand_tracker_frame_{frame_count:04d}.png", annotated)
                print(f"Saved frame {frame_count}")

            frame_count += 1

    cap.release()
    cv2.destroyAllWindows()


def run_image_tracker(
    image_path: str,
    model_path: str = "hand_landmarker.task",
    output_path: Optional[str] = None,
    num_hands: int = 2,
):
    """Run hand tracking on a single image.

    Args:
        image_path: Path to input image.
        model_path: Path to hand_landmarker.task.
        output_path: Optional path to save annotated image.
        num_hands: Maximum hands to track.
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return

    with HandTracker(
        model_path=model_path,
        num_hands=num_hands,
        running_mode=VisionTaskRunningMode.IMAGE,
    ) as tracker:
        result = tracker.detect(image)
        annotated = tracker.draw_results(image, result)

        if output_path:
            cv2.imwrite(output_path, annotated)
            print(f"Saved annotated image to {output_path}")

        cv2.imshow("Hand Tracker - Image", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        # Run on image file
        image_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else None
        run_image_tracker(image_path, output_path=output_path)
    else:
        # Run webcam
        run_webcam_tracker()