import argparse
import base64
import math
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


WINDOW_TITLE = "IA de reconocimiento"
PERSON_COLOR = (0, 255, 0)
HAND_COLOR = (255, 180, 0)
TEXT_COLOR = (0, 255, 255)
BASE_DIR = Path(__file__).resolve().parent
POSE_MODEL = BASE_DIR / "models" / "pose_landmarker_lite.task"
HAND_MODEL = BASE_DIR / "models" / "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

WRIST = 0
THUMB_TIP = 4
THUMB_IP = 3
INDEX_TIP = 8
INDEX_PIP = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP = 16
RING_PIP = 14
PINKY_TIP = 20
PINKY_PIP = 18


class PeopleDetector:
    def __init__(self, confidence: float) -> None:
        self.confidence = confidence
        ensure_model_exists(POSE_MODEL, "pose_landmarker_lite.task")
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=4,
            min_pose_detection_confidence=max(0.3, confidence),
            min_pose_presence_confidence=max(0.3, confidence),
            min_tracking_confidence=max(0.3, confidence),
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)
        self.timestamp_ms = 0
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def close(self) -> None:
        self.pose.close()

    def process(self, frame: np.ndarray) -> np.ndarray:
        output = frame.copy()
        pose_boxes = self._detect_with_pose(output)

        if not pose_boxes:
            pose_boxes = self._detect_with_hog(output)

        for x1, y1, x2, y2 in pose_boxes:
            cv2.rectangle(output, (x1, y1), (x2, y2), PERSON_COLOR, 2)
            cv2.putText(
                output,
                "Persona",
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                PERSON_COLOR,
                2,
                cv2.LINE_AA,
            )

        cv2.putText(
            output,
            f"Personas detectadas: {len(pose_boxes)}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
        return output

    def _detect_with_pose(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms += 33
        result = self.pose.detect_for_video(mp_image, self.timestamp_ms)
        if not result.pose_landmarks:
            return []

        height, width = frame.shape[:2]
        boxes: list[tuple[int, int, int, int]] = []
        for pose_landmarks in result.pose_landmarks:
            visible_points = [
                landmark
                for landmark in pose_landmarks
                if getattr(landmark, "visibility", 1.0) >= self.confidence
                and 0 <= landmark.x <= 1
                and 0 <= landmark.y <= 1
            ]
            if len(visible_points) < 6:
                continue

            xs = [int(point.x * width) for point in visible_points]
            ys = [int(point.y * height) for point in visible_points]
            padding_x = int(width * 0.04)
            padding_y = int(height * 0.06)

            x1 = max(0, min(xs) - padding_x)
            y1 = max(0, min(ys) - padding_y)
            x2 = min(width - 1, max(xs) + padding_x)
            y2 = min(height - 1, max(ys) + padding_y)
            boxes.append((x1, y1, x2, y2))
        return boxes

    def _detect_with_hog(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes, weights = self.hog.detectMultiScale(
            gray,
            winStride=(8, 8),
            padding=(16, 16),
            scale=1.04,
        )
        raw_boxes = [
            tuple(map(int, box))
            for box, weight in zip(boxes, weights)
            if float(weight) >= self.confidence
        ]
        filtered = non_max_suppression(raw_boxes, overlap_threshold=0.45)
        return [(x, y, x + w, y + h) for x, y, w, h in filtered]


class FingerCounter:
    def __init__(self, confidence: float) -> None:
        self.confidence = confidence
        ensure_model_exists(HAND_MODEL, "hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=max(0.4, confidence),
            min_hand_presence_confidence=max(0.4, confidence),
            min_tracking_confidence=max(0.4, confidence),
        )
        self.hands = vision.HandLandmarker.create_from_options(options)
        self.timestamp_ms = 0

    def close(self) -> None:
        self.hands.close()

    def process(self, frame: np.ndarray) -> np.ndarray:
        output = frame.copy()
        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms += 33
        result = self.hands.detect_for_video(mp_image, self.timestamp_ms)
        total_fingers = 0

        if result.hand_landmarks:
            handedness_list = result.handedness or []
            for index, hand_landmarks in enumerate(result.hand_landmarks):
                hand_label = "Unknown"
                if index < len(handedness_list) and handedness_list[index]:
                    hand_label = handedness_list[index][0].category_name

                raised_fingers = count_raised_fingers(hand_landmarks, hand_label)
                total_fingers += raised_fingers
                self._draw_hand(output, hand_landmarks, raised_fingers, hand_label)

        cv2.putText(
            output,
            f"Dedos levantados: {total_fingers}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
        return output

    def _draw_hand(self, frame: np.ndarray, hand_landmarks: list, raised_fingers: int, hand_label: str) -> None:
        height, width = frame.shape[:2]
        points = [(int(landmark.x * width), int(landmark.y * height)) for landmark in hand_landmarks]

        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2, cv2.LINE_AA)

        for index, point in enumerate(points):
            color = (0, 80, 255) if index in {THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP} else HAND_COLOR
            cv2.circle(frame, point, 5, color, -1, cv2.LINE_AA)

        wrist = hand_landmarks[WRIST]
        x = int(wrist.x * width)
        y = int(wrist.y * height)
        cv2.putText(
            frame,
            f"{hand_label}: {raised_fingers}",
            (max(0, x - 35), max(25, y - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            HAND_COLOR,
            2,
            cv2.LINE_AA,
        )


class SignLanguageRecognizer:
    def __init__(self, confidence: float) -> None:
        self.confidence = confidence
        ensure_model_exists(HAND_MODEL, "hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=max(0.4, confidence),
            min_hand_presence_confidence=max(0.4, confidence),
            min_tracking_confidence=max(0.4, confidence),
        )
        self.hands = vision.HandLandmarker.create_from_options(options)
        self.timestamp_ms = 0

    def close(self) -> None:
        self.hands.close()

    def process(self, frame: np.ndarray) -> np.ndarray:
        output = frame.copy()
        rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms += 33
        result = self.hands.detect_for_video(mp_image, self.timestamp_ms)
        detected_letter = "?"

        if result.hand_landmarks:
            handedness_list = result.handedness or []
            hand_label = "Unknown"
            if handedness_list and handedness_list[0]:
                hand_label = handedness_list[0][0].category_name

            hand_landmarks = result.hand_landmarks[0]
            detected_letter = classify_sign_letter(hand_landmarks, hand_label)
            self._draw_hand(output, hand_landmarks, detected_letter, hand_label)

        cv2.putText(
            output,
            f"Letra detectada: {detected_letter}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )
        return output

    def _draw_hand(self, frame: np.ndarray, hand_landmarks: list, letter: str, hand_label: str) -> None:
        height, width = frame.shape[:2]
        points = [(int(landmark.x * width), int(landmark.y * height)) for landmark in hand_landmarks]

        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 2, cv2.LINE_AA)

        for index, point in enumerate(points):
            color = (0, 80, 255) if index in {THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP} else HAND_COLOR
            cv2.circle(frame, point, 5, color, -1, cv2.LINE_AA)

        wrist = hand_landmarks[WRIST]
        x = int(wrist.x * width)
        y = int(wrist.y * height)
        cv2.putText(
            frame,
            f"{hand_label}: {letter}",
            (max(0, x - 35), max(25, y - 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            HAND_COLOR,
            2,
            cv2.LINE_AA,
        )


class RecognitionApp:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry("980x720")
        self.root.minsize(760, 560)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        source = int(args.source) if args.source.isdigit() else args.source
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"No se pudo abrir la fuente de video: {args.source}")

        self.people_detector = PeopleDetector(args.confidence)
        self.finger_counter = FingerCounter(args.confidence)
        self.sign_recognizer = SignLanguageRecognizer(args.confidence)
        self.running = True
        self.current_photo: tk.PhotoImage | None = None

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.people_label = self._create_tab("Personas")
        self.hands_label = self._create_tab("Contador de dedos")
        self.signs_label = self._create_tab("Letras")

    def _create_tab(self, title: str) -> tk.Label:
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        label = tk.Label(frame, bg="#111111")
        label.pack(fill=tk.BOTH, expand=True)
        return label

    def run(self) -> None:
        self._update_frame()
        self.root.mainloop()

    def close(self) -> None:
        self.running = False
        self.people_detector.close()
        self.finger_counter.close()
        self.sign_recognizer.close()
        self.capture.release()
        self.root.destroy()

    def _update_frame(self) -> None:
        if not self.running:
            return

        ok, frame = self.capture.read()
        if not ok:
            self.root.after(30, self._update_frame)
            return

        frame = cv2.flip(frame, 1)
        frame = resize_for_display(frame, self.args.max_width)
        active_tab = self.notebook.index(self.notebook.select())

        if active_tab == 0:
            processed = self.people_detector.process(frame)
            target_label = self.people_label
        elif active_tab == 1:
            processed = self.finger_counter.process(frame)
            target_label = self.hands_label
        else:
            processed = self.sign_recognizer.process(frame)
            target_label = self.signs_label

        self.current_photo = cv2_to_photo_image(processed)
        target_label.configure(image=self.current_photo)
        self.root.after(10, self._update_frame)


def resize_for_display(frame: np.ndarray, max_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame

    scale = max_width / width
    new_size = (max_width, int(height * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def non_max_suppression(boxes: list[tuple[int, int, int, int]], overlap_threshold: float) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []

    boxes_array = np.array(boxes, dtype=float)
    x1 = boxes_array[:, 0]
    y1 = boxes_array[:, 1]
    x2 = boxes_array[:, 0] + boxes_array[:, 2]
    y2 = boxes_array[:, 1] + boxes_array[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(y2)
    selected: list[int] = []

    while order.size > 0:
        current = order[-1]
        selected.append(current)
        order = order[:-1]

        xx1 = np.maximum(x1[current], x1[order])
        yy1 = np.maximum(y1[current], y1[order])
        xx2 = np.minimum(x2[current], x2[order])
        yy2 = np.minimum(y2[current], y2[order])

        width = np.maximum(0, xx2 - xx1 + 1)
        height = np.maximum(0, yy2 - yy1 + 1)
        overlap = (width * height) / areas[order]
        order = order[np.where(overlap <= overlap_threshold)]

    return [boxes[index] for index in selected]


def count_raised_fingers(landmarks: list, hand_label: str) -> int:
    fingers = 0

    if hand_label == "Right":
        thumb_is_up = landmarks[THUMB_TIP].x < landmarks[THUMB_IP].x
    elif hand_label == "Left":
        thumb_is_up = landmarks[THUMB_TIP].x > landmarks[THUMB_IP].x
    else:
        thumb_is_up = abs(landmarks[THUMB_TIP].x - landmarks[WRIST].x) > abs(
            landmarks[THUMB_IP].x - landmarks[WRIST].x
        )

    if thumb_is_up:
        fingers += 1

    finger_joints = [
        (INDEX_TIP, INDEX_PIP),
        (MIDDLE_TIP, MIDDLE_PIP),
        (RING_TIP, RING_PIP),
        (PINKY_TIP, PINKY_PIP),
    ]
    for tip, pip in finger_joints:
        if landmarks[tip].y < landmarks[pip].y:
            fingers += 1

    return fingers


def classify_sign_letter(landmarks: list, hand_label: str) -> str:
    states = finger_states(landmarks, hand_label)
    thumb = states["thumb"]
    index = states["index"]
    middle = states["middle"]
    ring = states["ring"]
    pinky = states["pinky"]

    extended_count = sum(states.values())
    thumb_index_distance = landmark_distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
    index_middle_distance = landmark_distance(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP])
    palm_width = max(landmark_distance(landmarks[5], landmarks[17]), 0.001)
    thumb_index_ratio = thumb_index_distance / palm_width
    index_middle_ratio = index_middle_distance / palm_width

    if not index and not middle and not ring and not pinky:
        return "A" if thumb else "E"

    if index and middle and ring and pinky and not thumb:
        return "B"

    if index and not middle and not ring and not pinky:
        return "L" if thumb else "D"

    if index and middle and not ring and not pinky:
        return "U" if index_middle_ratio < 0.35 else "V"

    if index and middle and ring and not pinky:
        return "W"

    if not index and not middle and not ring and pinky:
        return "Y" if thumb else "I"

    if index and middle and ring and pinky and thumb and thumb_index_ratio > 0.75:
        return "C"

    if middle and ring and pinky and thumb_index_ratio < 0.28:
        return "F"

    if extended_count == 0 and thumb_index_ratio < 0.55:
        return "O"

    return "?"


def finger_states(landmarks: list, hand_label: str) -> dict[str, bool]:
    if hand_label == "Right":
        thumb = landmarks[THUMB_TIP].x < landmarks[THUMB_IP].x
    elif hand_label == "Left":
        thumb = landmarks[THUMB_TIP].x > landmarks[THUMB_IP].x
    else:
        thumb = abs(landmarks[THUMB_TIP].x - landmarks[WRIST].x) > abs(
            landmarks[THUMB_IP].x - landmarks[WRIST].x
        )

    return {
        "thumb": thumb,
        "index": landmarks[INDEX_TIP].y < landmarks[INDEX_PIP].y,
        "middle": landmarks[MIDDLE_TIP].y < landmarks[MIDDLE_PIP].y,
        "ring": landmarks[RING_TIP].y < landmarks[RING_PIP].y,
        "pinky": landmarks[PINKY_TIP].y < landmarks[PINKY_PIP].y,
    }


def landmark_distance(first, second) -> float:
    return math.sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (getattr(first, "z", 0.0) - getattr(second, "z", 0.0)) ** 2
    )


def ensure_model_exists(model_path: Path, model_name: str) -> None:
    if model_path.exists():
        return

    raise FileNotFoundError(
        f"Falta el modelo {model_name}. Debe estar en: {model_path}. "
        "Ejecuta nuevamente la preparacion del proyecto o descarga los modelos MediaPipe .task."
    )


def cv2_to_photo_image(frame: np.ndarray) -> tk.PhotoImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ok, buffer = cv2.imencode(".png", rgb)
    if not ok:
        raise RuntimeError("No se pudo convertir el frame para mostrarlo.")
    data = base64.b64encode(buffer).decode("ascii")
    return tk.PhotoImage(data=data)


def run_image(source: Path, args: argparse.Namespace) -> None:
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {source}")

    image = resize_for_display(image, args.max_width)
    detector = PeopleDetector(args.confidence)
    output = detector.process(image)
    detector.close()

    if args.output:
        cv2.imwrite(str(args.output), output)
        print(f"Imagen guardada en: {args.output}")

    cv2.imshow("Personas detectadas", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconoce personas y cuenta dedos levantados usando la camara."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camara, video o imagen. Usa 0 para la webcam principal.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Ruta para guardar la imagen procesada cuando --source es una imagen.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=900,
        help="Ancho maximo usado para procesar y mostrar la imagen.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.55,
        help="Confianza minima de deteccion. Sube este valor si hay falsos positivos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if source_path.suffix.lower() in image_extensions:
        run_image(source_path, args)
        return

    app = RecognitionApp(args)
    app.run()


if __name__ == "__main__":
    main()
