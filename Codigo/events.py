"""Conversão de deteções em eventos e respetivo registo."""

import json
import logging
from datetime import datetime
from pathlib import Path
import time

import cv2

from config import EVENT_COOLDOWN_SECONDS, GESTURE_CONFIRMATION_FRAMES


class EventManager:
    def __init__(self):
        self.candidates = {}
        self.last_event_time = {}
        self.status = "à espera de interação"
        self.face_was_detected = False
        self.face_action_candidate = None
        self.face_action_frames = 0
        self.last_face_action_time = 0.0

    def update(self, result):
        novos_eventos = []
        agora = time.monotonic()

        # Evento facial: entrada e saída da face.
        face_agora = result["face_detected"]
        if face_agora and not self.face_was_detected:
            novos_eventos.append(self._event("face_detected"))
        elif not face_agora and self.face_was_detected:
            novos_eventos.append(self._event("face_lost"))
        self.face_was_detected = face_agora

        # Eventos faciais: exigimos alguns fotogramas consecutivos para evitar
        # mensagens a piscar por causa de pequenas falhas de deteção.
        face_action = result.get("face", {}).get("action")
        if face_action:
            if face_action == self.face_action_candidate:
                self.face_action_frames += 1
            else:
                self.face_action_candidate = face_action
                self.face_action_frames = 1
            if self.face_action_frames >= 2 and agora - self.last_face_action_time >= 0.45:
                novos_eventos.append(self._event(face_action.replace(" ", "_")))
                self.last_face_action_time = agora
        else:
            self.face_action_candidate = None
            self.face_action_frames = 0

        # Eventos de gesto da mão com confirmação em vários fotogramas.
        gestos = [mao["gesture"] for mao in result["hands"]]
        gesto_atual = next(
            (g for g in gestos if g != "desconhecido"),
            None
        )

        if gesto_atual is None:
            self.candidates.clear()
        else:
            self.candidates[gesto_atual] = self.candidates.get(gesto_atual, 0) + 1
            for outro in list(self.candidates):
                if outro != gesto_atual:
                    self.candidates[outro] = 0

            if self.candidates[gesto_atual] >= GESTURE_CONFIRMATION_FRAMES:
                ultimo = self.last_event_time.get(gesto_atual, 0)
                if agora - ultimo >= EVENT_COOLDOWN_SECONDS:
                    novos_eventos.append(self._event(gesto_atual))
                    self.last_event_time[gesto_atual] = agora
                self.candidates[gesto_atual] = 0

        if face_action and self.face_action_frames >= 2:
            self.status = face_action
        elif gesto_atual:
            self.status = gesto_atual
        elif face_agora:
            self.status = "face detetada"
        else:
            self.status = "à espera de interação"

        return novos_eventos

    def _event(self, nome):
        evento = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event": nome,
        }
        logging.info("Evento: %s", nome)
        return evento

    def current_status(self):
        return self.status


class EventLogger:
    def __init__(self, evidence_dir):
        self.directory = Path(evidence_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.json_path = self.directory / "eventos.json"
        self.events = self._load()

    def _load(self):
        if not self.json_path.exists():
            return []
        try:
            dados = json.loads(self.json_path.read_text(encoding="utf-8"))
            return dados if isinstance(dados, list) else []
        except json.JSONDecodeError:
            logging.warning("O ficheiro eventos.json está inválido; será criado um novo.")
            return []

    def add(self, event):
        self.events.append(event)
        self.json_path.write_text(
            json.dumps(self.events, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def save_screenshot(self, frame):
        agora = datetime.now().strftime("%Y%m%d_%H%M%S")
        destino = self.directory / f"captura_{agora}.png"
        cv2.imwrite(str(destino), frame)
        logging.info("Captura guardada em %s", destino)
