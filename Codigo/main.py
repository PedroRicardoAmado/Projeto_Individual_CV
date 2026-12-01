"""Ponto de entrada do Estúdio Interativo.

Execução:
    python main.py
    python main.py --camera 1
    python main.py --no-mirror

Modelos MediaPipe necessários em Codigo/modelos/:
    face_landmarker.task
    hand_landmarker.task
"""

import argparse
import logging
from pathlib import Path

import cv2

from avatar import Avatar
from camera import Camera
from config import (
    CAMERA_INDEX, DEBUG, EVIDENCE_DIR, FACE_MODEL, HAND_MODEL,
    MIRROR_CAMERA, SPRITE_PATH, WINDOW_NAME,
)
from events import EventManager, EventLogger
from perception import Perception


def argumentos():
    parser = argparse.ArgumentParser(description="Estúdio Interativo - CV")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX,
                        help="Índice da webcam (por omissão: 0).")
    parser.add_argument("--no-mirror", action="store_true",
                        help="Desativa o espelhamento da imagem.")
    parser.add_argument("--debug", action="store_true",
                        help="Mostra informação de depuração.")
    return parser.parse_args()


def main():
    args = argumentos()
    espelhar = MIRROR_CAMERA and not args.no_mirror
    debug = DEBUG or args.debug

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    camera = None
    percecao = None

    try:
        camera = Camera(args.camera, espelhar)
        percecao = Perception(FACE_MODEL, HAND_MODEL)
        avatar = Avatar(SPRITE_PATH)
        eventos = EventManager()
        registo = EventLogger(EVIDENCE_DIR)

        logging.info("Aplicação iniciada. Teclas: q sair | s captura | d debug")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            frame, timestamp_ms = camera.read()
            if frame is None:
                logging.warning("Não foi possível obter imagem da webcam.")
                break

            # 1. Deteção facial e das mãos.
            resultado = percecao.process(frame, timestamp_ms)

            # 2. Reconhecimento de eventos e filtragem temporal.
            eventos_ativos = eventos.update(resultado)
            for evento in eventos_ativos:
                registo.add(evento)

            # 3. Preparação da imagem final e composição do avatar.
            imagem = frame.copy()
            imagem = avatar.draw(imagem, resultado, eventos.current_status())

            # 4. Informação de estado.
            desenha_hud(imagem, resultado, eventos.current_status(), debug)
            cv2.imshow(WINDOW_NAME, imagem)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            if tecla == ord("s"):
                registo.save_screenshot(imagem)
            if tecla == ord("d"):
                debug = not debug

    except FileNotFoundError as erro:
        logging.error("%s", erro)
    except Exception:
        logging.exception("Ocorreu um erro na aplicação.")
    finally:
        if percecao is not None:
            percecao.close()
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()
        logging.info("Aplicação terminada.")


def desenha_hud(imagem, resultado, estado, debug):
    """Desenha informação simples para perceber o estado do programa."""
    altura, largura = imagem.shape[:2]
    cv2.rectangle(imagem, (0, 0), (largura, 72), (25, 25, 25), -1)

    face = "detetada" if resultado["face_detected"] else "não detetada"
    texto = f"Face: {face} | Gesto: {estado}"
    cv2.putText(imagem, texto, (15, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(imagem, "q: sair   s: captura   d: debug", (15, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA)

    if debug:
        cv2.putText(imagem, f"FPS: {resultado['fps']:.1f}",
                    (largura - 130, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 220, 255), 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()
