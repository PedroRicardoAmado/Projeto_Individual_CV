"""Deteção de face e mãos com MediaPipe Tasks.

Nesta primeira versão:
- Face Landmarker: presença da face, blendshapes e matriz facial.
- Hand Landmarker: landmarks e classificação de cinco gestos simples.

A deteção de corpo e de objetos (YOLO) será acrescentada numa fase posterior.
"""

from pathlib import Path
import math
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class Perception:
    def __init__(self, face_model_path, hand_model_path):
        self._check_model(face_model_path)
        self._check_model(hand_model_path)

        base_face = python.BaseOptions(model_asset_path=str(face_model_path))
        face_options = vision.FaceLandmarkerOptions(
            base_options=base_face,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.face_detector = vision.FaceLandmarker.create_from_options(face_options)

        base_hand = python.BaseOptions(model_asset_path=str(hand_model_path))
        hand_options = vision.HandLandmarkerOptions(
            base_options=base_hand,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)

        self.last_timestamp = -1
        self.previous_time = time.perf_counter()
        self.fps = 0.0

    @staticmethod
    def _check_model(path):
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Não encontrei o modelo: {path}\n"
                "Cria a pasta Codigo/modelos e coloca lá o ficheiro .task indicado."
            )

    def process(self, frame, timestamp_ms):
        # O MediaPipe VIDEO exige timestamps crescentes.
        timestamp_ms = max(timestamp_ms, self.last_timestamp + 1)
        self.last_timestamp = timestamp_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_result = self.face_detector.detect_for_video(mp_image, timestamp_ms)
        hand_result = self.hand_detector.detect_for_video(mp_image, timestamp_ms)

        face_data = self._read_face(face_result)
        face_data["action"] = detect_face_action(face_data)
        hands_data = self._read_hands(hand_result)

        agora = time.perf_counter()
        intervalo = agora - self.previous_time
        if intervalo > 0:
            fps_instantaneo = 1.0 / intervalo
            self.fps = fps_instantaneo if self.fps == 0 else (
                0.9 * self.fps + 0.1 * fps_instantaneo
            )
        self.previous_time = agora

        return {
            "face_detected": face_data["detected"],
            "face": face_data,
            "hands": hands_data,
            "fps": self.fps,
        }

    def _read_face(self, result):
        dados = {
            "detected": bool(result.face_landmarks),
            "landmarks": result.face_landmarks[0] if result.face_landmarks else None,
            "blendshapes": {},
            "matrix": None,
        }

        if result.face_blendshapes:
            for categoria in result.face_blendshapes[0]:
                dados["blendshapes"][categoria.category_name] = categoria.score

        if result.facial_transformation_matrixes:
            dados["matrix"] = result.facial_transformation_matrixes[0]

        return dados

    def _read_hands(self, result):
        maos = []
        if not result.hand_landmarks:
            return maos

        for landmarks in result.hand_landmarks:
            gesto = classify_hand_gesture(landmarks)
            maos.append({
                "landmarks": landmarks,
                "gesture": gesto,
            })
        return maos

    def close(self):
        self.face_detector.close()
        self.hand_detector.close()


def detect_face_action(face):
    """Deteta ações faciais simples a partir dos blendshapes e landmarks.

    Devolve None quando não há uma ação suficientemente evidente.
    Os limiares são valores iniciais e podem precisar de ajuste à webcam.
    """
    if not face or not face.get("detected"):
        return None

    blendshapes = face.get("blendshapes") or {}

    # Piscadela: o Face Landmarker fornece um score para cada olho (0..1).
    blink_left = blendshapes.get("eyeBlinkLeft", 0.0)
    blink_right = blendshapes.get("eyeBlinkRight", 0.0)
    if max(blink_left, blink_right) >= 0.55:
        return "piscadela"

    # Boca aberta: preferimos o blendshape jawOpen; usamos os landmarks
    # dos lábios como alternativa caso o score não esteja disponível.
    jaw_open = blendshapes.get("jawOpen", 0.0)
    if jaw_open >= 0.35:
        return "boca_aberta"

    landmarks = face.get("landmarks")
    if landmarks and len(landmarks) > 308:
        # Distância vertical entre os lábios, normalizada pela largura da boca.
        altura_boca = abs(landmarks[13].y - landmarks[14].y)
        largura_boca = abs(landmarks[78].x - landmarks[308].x)
        if largura_boca > 0 and altura_boca / largura_boca > 0.22:
            return "boca_aberta"

        # Estimativa simples de rotação horizontal: compara a posição do nariz
        # com o centro dos olhos. Não substitui uma estimativa 3D da pose.
        olho_esquerdo = landmarks[33]
        olho_direito = landmarks[263]
        nariz = landmarks[1]
        centro_olhos = (olho_esquerdo.x + olho_direito.x) / 2.0
        distancia_olhos = abs(olho_direito.x - olho_esquerdo.x)
        if distancia_olhos > 0:
            desvio_nariz = (nariz.x - centro_olhos) / distancia_olhos
            if abs(desvio_nariz) > 0.18:
                return "cabeca_virada"

    return None


def classify_hand_gesture(points):
    """Classificação inicial por regras geométricas sobre os landmarks.

    A regra é deliberadamente simples e deve ser afinada com testes reais.
    Os pontos são normalizados pelo MediaPipe (0..1).
    """
    # Para indicador, médio, anelar e mínimo: ponta acima da articulação intermédia.
    extended = []
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        extended.append(points[tip].y < points[pip].y)

    # O polegar é avaliado pela distância à palma; é uma aproximação inicial.
    thumb_extended = math.dist(
        (points[4].x, points[4].y),
        (points[5].x, points[5].y)
    ) > math.dist(
        (points[3].x, points[3].y),
        (points[5].x, points[5].y)
    )

    indicador, medio, anelar, minimo = extended
    total = sum(extended) + int(thumb_extended)

    if total >= 4:
        return "palma_aberta"
    if total == 0:
        return "punho"
    if indicador and medio and not anelar and not minimo:
        return "paz"
    if thumb_extended and not indicador and not medio and not anelar and not minimo:
        return "polegar_cima"
    if indicador and not medio and not anelar and not minimo:
        return "apontar"

    return "desconhecido"
