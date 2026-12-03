"""Configurações gerais do projeto. Alterar caminhos e parâmetros aqui."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

CAMERA_INDEX = 0
MIRROR_CAMERA = True
DEBUG = False
WINDOW_NAME = "Estudio Interativo - CV"

MODEL_DIR = BASE_DIR / "modelos"
FACE_MODEL = MODEL_DIR / "face_landmarker.task"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"

SPRITE_DIR = PROJECT_DIR / "Sprites"
SPRITE_PATH = SPRITE_DIR / "idle.png"
EVIDENCE_DIR = PROJECT_DIR / "Evidencias"

# Um evento só é confirmado depois de aparecer este número de frames seguidos.
GESTURE_CONFIRMATION_FRAMES = 4
EVENT_COOLDOWN_SECONDS = 1.0
GESTURE_CONFIRMATION_FRAMES = 4

# Dimensão máxima aproximada do avatar na janela.
AVATAR_HEIGHT = 260
