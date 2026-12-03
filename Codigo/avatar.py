"""Carregamento e composição dos sprites do avatar 2D."""

from pathlib import Path
import cv2
import numpy as np

from config import AVATAR_HEIGHT


class Avatar:
    # Liga cada movimento/expressão ao respetivo ficheiro PNG.
    SPRITE_FILES = {
        "idle": "idle.png",
        "piscadela": "Piscada.png",
        "boca_aberta": "Boca_Aberta.png",
        "punho": "Zangado.png",
        "palma_aberta": "Ascenar.png",
    }

    def __init__(self, sprite_path):
        self.sprite_dir = Path(sprite_path).parent
        self.sprites = {}

        for estado, nome_ficheiro in self.SPRITE_FILES.items():
            caminho = self.sprite_dir / nome_ficheiro
            if not caminho.is_file():
                if estado == "idle":
                    raise FileNotFoundError(f"Não encontrei o sprite principal: {caminho}")
                continue

            sprite = cv2.imread(str(caminho), cv2.IMREAD_UNCHANGED)
            if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4:
                raise ValueError(f"O sprite {caminho} deve ser um PNG com transparência.")

            # Remove as margens transparentes para o boneco não ficar minúsculo.
            alpha = sprite[:, :, 3]
            pontos = cv2.findNonZero((alpha > 0).astype(np.uint8))
            if pontos is not None:
                x, y, w, h = cv2.boundingRect(pontos)
                sprite = sprite[y:y + h, x:x + w]

            self.sprites[estado] = sprite

        if "idle" not in self.sprites:
            raise FileNotFoundError("O ficheiro Sprites/idle.png é obrigatório.")

    def draw(self, frame, perception, status):
        """Desenha o sprite correspondente ao movimento; usa idle se não houver."""
        altura, largura = frame.shape[:2]

        # Estados sem sprite próprio (por exemplo, paz ou polegar_cima)
        # mantêm o sprite normal até existir uma imagem específica.
        sprite = self.sprites.get(status, self.sprites["idle"])
        sprite = self._resize_sprite(sprite, AVATAR_HEIGHT)

        h, w = sprite.shape[:2]
        x = largura - w - 25
        y = max(80, (altura - h) // 2)
        alpha_composite(frame, sprite, x, y)

        mensagem = status if status else "idle"
        (tw, _), _ = cv2.getTextSize(mensagem, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x_texto = max(5, min(largura - tw - 5, x + w // 2 - tw // 2))
        texto_y = min(altura - 18, y + h + 28)
        cv2.putText(frame, mensagem, (x_texto, texto_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        return frame

    @staticmethod
    def _resize_sprite(sprite, target_height):
        h, w = sprite.shape[:2]
        escala = target_height / h
        novo_tamanho = (max(1, int(w * escala)), max(1, int(h * escala)))
        return cv2.resize(sprite, novo_tamanho, interpolation=cv2.INTER_AREA)


def alpha_composite(background, sprite, x, y):
    """Composição BGRA sobre BGR através do canal alfa."""
    altura, largura = background.shape[:2]
    h, w = sprite.shape[:2]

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
