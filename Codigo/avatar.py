"""Desenho e composição do avatar 2D."""

from pathlib import Path
import cv2
import numpy as np

from config import AVATAR_HEIGHT


class Avatar:
    def __init__(self, sprite_path):
        self.sprite = None
        self.sprite_path = Path(sprite_path)

        if self.sprite_path.is_file():
            self.sprite = cv2.imread(str(self.sprite_path), cv2.IMREAD_UNCHANGED)
            if self.sprite is None:
                raise RuntimeError(f"Não foi possível ler o sprite {self.sprite_path}.")
            if self.sprite.ndim != 3 or self.sprite.shape[2] != 4:
                raise ValueError("O avatar.png deve ser PNG com transparência (canal alfa).")

    def draw(self, frame, perception, status):
        """Coloca o avatar no lado direito da imagem.

        Enquanto não existir um sprite, desenha-se uma figura temporária com OpenCV.
        """
        altura, largura = frame.shape[:2]
        centro_x = int(largura * 0.82)

        if self.sprite is None:
            self._draw_placeholder(frame, status)
            texto_y = min(altura - 18, int(altura * 0.52) + 205)
        else:
            sprite = self._resize_sprite(self.sprite, AVATAR_HEIGHT)
            h, w = sprite.shape[:2]
            x = largura - w - 25
            y = max(80, (altura - h) // 2)
            alpha_composite(frame, sprite, x, y)
            centro_x = x + w // 2
            texto_y = min(altura - 18, y + h + 28)

        mensagem = status if status else "à espera de movimento"
        (tw, th), _ = cv2.getTextSize(mensagem, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x_texto = max(5, min(largura - tw - 5, centro_x - tw // 2))
        cv2.putText(frame, mensagem, (x_texto, texto_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        return frame

    @staticmethod
    def _resize_sprite(sprite, target_height):
        h, w = sprite.shape[:2]
        escala = target_height / h
        novo_tamanho = (max(1, int(w * escala)), max(1, int(h * escala)))
        return cv2.resize(sprite, novo_tamanho, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _draw_placeholder(frame, status):
        """Avatar provisório: serve para testar a composição antes dos sprites finais."""
        altura, largura = frame.shape[:2]
        centro_x = int(largura * 0.82)
        centro_y = int(altura * 0.52)

        cv2.ellipse(frame, (centro_x, centro_y - 65), (48, 58),
                    0, 0, 360, (210, 185, 160), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (centro_x, centro_y + 65), (65, 85),
                    0, 0, 360, (150, 100, 210), -1, cv2.LINE_AA)
        cv2.circle(frame, (centro_x - 17, centro_y - 72), 5, (30, 30, 30), -1)
        cv2.circle(frame, (centro_x + 17, centro_y - 72), 5, (30, 30, 30), -1)
        cv2.ellipse(frame, (centro_x, centro_y - 48), (13, 6),
                    0, 0, 180, (40, 40, 180), 2, cv2.LINE_AA)
        cv2.putText(frame, "AVATAR", (centro_x - 42, centro_y + 175),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def alpha_composite(background, sprite, x, y):
    """Composição BGRA sobre BGR, reutilizando a técnica do TP1."""
    altura, largura = background.shape[:2]
    h, w = sprite.shape[:2]

    # Recorta o sprite se ultrapassar os limites da imagem.
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(largura, x + w), min(altura, y + h)
    if x1 >= x2 or y1 >= y2:
        return

    sprite_crop = sprite[y1 - y:y2 - y, x1 - x:x2 - x]
    fundo_crop = background[y1:y2, x1:x2]

    alpha = sprite_crop[:, :, 3:4].astype(np.float32) / 255.0
    cor = sprite_crop[:, :, :3].astype(np.float32)
    mistura = alpha * cor + (1.0 - alpha) * fundo_crop.astype(np.float32)
    background[y1:y2, x1:x2] = mistura.astype(np.uint8)
