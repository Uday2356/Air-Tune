"""Gesture Control Module for System Volume and Brightness.

Extends the HandTracker to control system volume (left hand) and
screen brightness (right hand) using pinch gestures.
"""

import os
import sys
import platform
import numpy as np
import cv2
from typing import Optional, Tuple, List
from dataclasses import dataclass

from hand_tracker import HandTracker
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# Detect operating system
IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"

# Linux/Cloud deployment warning
if IS_LINUX and "STREAMLIT_SHARING" in os.environ:
    print("⚠️  AirTune running on Streamlit Cloud (Linux)")
    print("   Hardware control (volume/brightness) is disabled.")
    print("   Hand tracking visualization only.")


# Landmark indices
THUMB_TIP = 4
INDEX_FINGER_TIP = 8


@dataclass
class ControlConfig:
    """Configuration for a single control (volume or brightness)."""
    min_distance: float = 0.02    # Normalized distance when fingers are pinched
    max_distance: float = 0.25    # Normalized distance when fingers are spread
    min_value: float = 0.0        # Minimum output value (0%)
    max_value: float = 100.0      # Maximum output value (100%)
    dead_zone: float = 0.01       # Distance change threshold to trigger update
    smoothing: float = 0.3        # Smoothing factor (0-1, higher = smoother)


class GestureController:
    """Controls system settings via hand gestures."""

    def __init__(
        self,
        model_path: str = "hand_landmarker.task",
        num_hands: int = 2,
        volume_config: Optional[ControlConfig] = None,
        brightness_config: Optional[ControlConfig] = None,
    ):
        """Initialize the gesture controller.

        Args:
            model_path: Path to the hand_landmarker.task model file.
            num_hands: Maximum number of hands to detect.
            volume_config: Configuration for volume control (left hand).
            brightness_config: Configuration for brightness control (right hand).
        """
        self.tracker = HandTracker(
            model_path=model_path,
            num_hands=num_hands,
            running_mode=VisionTaskRunningMode.VIDEO,
        )

        self.volume_config = volume_config or ControlConfig()
        self.brightness_config = brightness_config or ControlConfig()

        # State for smoothing
        self._last_volume: Optional[float] = None
        self._last_brightness: Optional[float] = None

        # Initialize system controllers
        self._init_volume_control()
        self._init_brightness_control()

    def _init_volume_control(self) -> None:
        """Initialize Windows volume control via pycaw."""
        if not IS_WINDOWS:
            print("Info: Volume control disabled on non-Windows platform")
            self._volume_interface = None
            self._volume_available = False
            self._last_volume = 50.0  # Default for visualization
            return

        try:
            from pycaw.pycaw import AudioUtilities

            devices = AudioUtilities.GetSpeakers()
            self._volume_interface = devices.EndpointVolume
            self._volume_available = True
            # Get current volume as initial value
            self._last_volume = self._volume_interface.GetMasterVolumeLevelScalar() * 100
        except Exception as e:
            print(f"Warning: Volume control unavailable: {e}")
            self._volume_interface = None
            self._volume_available = False
            self._last_volume = 50.0

    def _init_brightness_control(self) -> None:
        """Initialize screen brightness control."""
        if not IS_WINDOWS:
            print("Info: Brightness control disabled on non-Windows platform")
            self._sbc = None
            self._brightness_available = False
            self._last_brightness = 50.0  # Default for visualization
            return

        try:
            import screen_brightness_control as sbc
            self._sbc = sbc
            self._brightness_available = True
            # Get current brightness as initial value
            current = sbc.get_brightness(display=0)
            self._last_brightness = float(current[0]) if isinstance(current, list) else float(current)
        except Exception as e:
            print(f"Warning: Brightness control unavailable: {e}")
            self._sbc = None
            self._brightness_available = False
            self._last_brightness = 50.0

    @staticmethod
    def _get_landmark_coords(
        landmarks: List[NormalizedLandmark],
        idx: int,
    ) -> Optional[Tuple[float, float, float]]:
        """Get normalized (x, y, z) coordinates for a landmark index."""
        if idx >= len(landmarks):
            return None
        lm = landmarks[idx]
        if lm.x is None or lm.y is None:
            return None
        return (lm.x, lm.y, lm.z or 0.0)

    @staticmethod
    def _euclidean_distance(
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
    ) -> float:
        """Calculate 3D Euclidean distance between two points."""
        return np.sqrt(
            (p1[0] - p2[0]) ** 2 +
            (p1[1] - p2[1]) ** 2 +
            (p1[2] - p2[2]) ** 2
        )

    def _map_distance_to_value(
        self,
        distance: float,
        config: ControlConfig,
    ) -> float:
        """Map finger distance to control value with clamping."""
        value = np.interp(
            distance,
            [config.min_distance, config.max_distance],
            [config.min_value, config.max_value],
        )
        return float(np.clip(value, config.min_value, config.max_value))

    def _apply_smoothing(
        self,
        target: float,
        smoothing: float,
        dead_zone: float,
        last_value: Optional[float],
    ) -> Optional[float]:
        """Apply smoothing and dead zone. Returns new value or None if no update needed."""
        if last_value is None:
            return target

        # Dead zone: ignore small changes
        if abs(target - last_value) < dead_zone * 100:  # Scale dead zone to 0-100 range
            return None

        # Exponential smoothing
        smoothed = last_value + smoothing * (target - last_value)
        return smoothed

    def _update_volume(self, distance: float) -> Optional[float]:
        """Update system volume based on left hand pinch distance."""
        if not self._volume_available:
            return None

        target = self._map_distance_to_value(distance, self.volume_config)
        smoothed = self._apply_smoothing(
            target, self.volume_config.smoothing,
            self.volume_config.dead_zone, self._last_volume
        )

        if smoothed is not None:
            try:
                self._volume_interface.SetMasterVolumeLevelScalar(smoothed / 100.0, None)
                self._last_volume = smoothed
                return smoothed
            except Exception as e:
                print(f"Volume update failed: {e}")
        return None

    def _update_brightness(self, distance: float) -> Optional[float]:
        """Update screen brightness based on right hand pinch distance."""
        if not self._brightness_available:
            return None

        target = self._map_distance_to_value(distance, self.brightness_config)
        smoothed = self._apply_smoothing(
            target, self.brightness_config.smoothing,
            self.brightness_config.dead_zone, self._last_brightness
        )

        if smoothed is not None:
            try:
                self._sbc.set_brightness(int(smoothed), display=0)
                self._last_brightness = smoothed
                return smoothed
            except Exception as e:
                print(f"Brightness update failed: {e}")
        return None

    def process_frame(self, frame: np.ndarray, timestamp_ms: int = 0) -> Tuple[np.ndarray, dict]:
        """Process a single frame: detect hands, update controls, draw UI.

        Args:
            frame: BGR image frame.
            timestamp_ms: Frame timestamp in milliseconds.

        Returns:
            Tuple of (annotated_frame, status_dict).
        """
        # Mirror for natural interaction
        frame = cv2.flip(frame, 1)

        # Detect hands
        result = self.tracker.detect(frame, timestamp_ms)

        # Draw landmarks and labels
        annotated = self.tracker.draw_results(frame, result, timestamp_ms)

        status = {
            "volume": self._last_volume,
            "brightness": self._last_brightness,
            "left_hand_detected": False,
            "right_hand_detected": False,
            "left_distance": None,
            "right_distance": None,
        }

        # Process each detected hand
        if result.hand_landmarks:
            for hand_landmarks, handedness_list in zip(
                result.hand_landmarks, result.handedness
            ):
                if not handedness_list:
                    continue

                handedness = handedness_list[0]
                label = handedness.category_name or handedness.display_name or "Unknown"
                hand_key = label.lower()

                # Get thumb tip and index finger tip positions
                thumb = self._get_landmark_coords(hand_landmarks, THUMB_TIP)
                index = self._get_landmark_coords(hand_landmarks, INDEX_FINGER_TIP)

                if thumb is None or index is None:
                    continue

                # Calculate 3D distance
                distance = self._euclidean_distance(thumb, index)

                # Update appropriate control
                if hand_key == "left":
                    status["left_hand_detected"] = True
                    status["left_distance"] = distance
                    new_volume = self._update_volume(distance)
                    if new_volume is not None:
                        status["volume"] = new_volume
                elif hand_key == "right":
                    status["right_hand_detected"] = True
                    status["right_distance"] = distance
                    new_brightness = self._update_brightness(distance)
                    if new_brightness is not None:
                        status["brightness"] = new_brightness

                # Draw pinch line and distance on frame
                self._draw_pinch_visualization(
                    annotated, hand_landmarks, distance, label
                )

        # Draw control status UI
        self._draw_status_ui(annotated, status)

        return annotated, status

    def _draw_pinch_visualization(
        self,
        image: np.ndarray,
        landmarks: List[NormalizedLandmark],
        distance: float,
        label: str,
    ) -> None:
        """Draw line between thumb and index finger with distance."""
        h, w = image.shape[:2]
        from hand_tracker import normalized_to_pixel

        thumb = landmarks[THUMB_TIP]
        index = landmarks[INDEX_FINGER_TIP]

        if thumb.x is None or thumb.y is None or index.x is None or index.y is None:
            return

        thumb_px = normalized_to_pixel(thumb.x, thumb.y, w, h)
        index_px = normalized_to_pixel(index.x, index.y, w, h)

        if thumb_px and index_px:
            color = (0, 255, 0) if label.lower() == "left" else (255, 0, 0)
            cv2.line(image, thumb_px, index_px, color, 3)
            cv2.circle(image, thumb_px, 8, color, -1)
            cv2.circle(image, index_px, 8, color, -1)

            # Show distance at midpoint
            mid_x = (thumb_px[0] + index_px[0]) // 2
            mid_y = (thumb_px[1] + index_px[1]) // 2
            cv2.putText(
                image, f"{distance:.3f}", (mid_x, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA
            )

    def _draw_status_ui(self, image: np.ndarray, status: dict) -> None:
        """Draw control status overlay."""
        h, w = image.shape[:2]

        # Volume bar (left side)
        vol = status.get("volume", 0) or 0
        self._draw_vertical_bar(
            image, x=30, y=h - 180, width=20, height=150,
            value=vol, max_value=100,
            color=(0, 255, 0), label="VOL", detected=status["left_hand_detected"]
        )

        # Brightness bar (right side)
        bright = status.get("brightness", 0) or 0
        self._draw_vertical_bar(
            image, x=w - 50, y=h - 180, width=20, height=150,
            value=bright, max_value=100,
            color=(255, 0, 0), label="BRT", detected=status["right_hand_detected"]
        )

        # Distance indicators
        if status["left_distance"] is not None:
            cv2.putText(
                image, f"L: {status['left_distance']:.3f}",
                (30, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA
            )
        if status["right_distance"] is not None:
            cv2.putText(
                image, f"R: {status['right_distance']:.3f}",
                (w - 150, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA
            )

    @staticmethod
    def _draw_vertical_bar(
        image: np.ndarray,
        x: int, y: int, width: int, height: int,
        value: float, max_value: float,
        color: Tuple[int, int, int], label: str, detected: bool
    ) -> None:
        """Draw a vertical progress bar."""
        # Background
        cv2.rectangle(image, (x, y), (x + width, y + height), (50, 50, 50), -1)
        cv2.rectangle(image, (x, y), (x + width, y + height), (200, 200, 200), 2)

        # Fill
        fill_height = int(height * (value / max_value))
        fill_y = y + height - fill_height
        cv2.rectangle(image, (x, fill_y), (x + width, y + height), color, -1)

        # Label
        cv2.putText(
            image, label, (x - 5, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color if detected else (128, 128, 128), 2, cv2.LINE_AA
        )

        # Value text
        cv2.putText(
            image, f"{int(value)}%", (x - 10, y + height + 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA
        )

    def run(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        """Run the gesture control loop on webcam."""
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return

        print("Starting gesture control... Press 'q' to quit.")
        print("  Left hand (pinch): Volume control")
        print("  Right hand (pinch): Brightness control")

        frame_count = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break

                timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                if timestamp_ms == 0:
                    timestamp_ms = frame_count * 33

                annotated, status = self.process_frame(frame, timestamp_ms)

                cv2.imshow("Gesture Control", annotated)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

                frame_count += 1
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.close()

    def close(self) -> None:
        """Release resources."""
        self.tracker.close()


def main():
    """Entry point for gesture control."""
    if IS_LINUX and "STREAMLIT_SHARING" in os.environ:
        print("=" * 60)
        print("AirTune - Streamlit Cloud Deployment")
        print("=" * 60)
        print("⚠️  Running in cloud mode - hardware control disabled")
        print("   This demo shows hand tracking visualization only.")
        print("   For full volume/brightness control, run locally on Windows.")
        print("=" * 60)

    controller = GestureController()
    try:
        controller.run()
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        controller.close()


if __name__ == "__main__":
    main()


    