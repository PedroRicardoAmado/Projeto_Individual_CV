# Código — Estúdio Interativo

## Conteúdo

- `main.py`: ciclo principal da aplicação.
- `camera.py`: captura e espelhamento da webcam.
- `perception.py`: deteção da face e das mãos com MediaPipe Tasks.
- `events.py`: confirmação temporal dos eventos e registo JSON.
- `avatar.py`: desenho do avatar e composição PNG com transparência.
- `config.py`: caminhos e parâmetros.
- `requirements.txt`: dependências Python.

## Preparação

Recomenda-se Python 3.11 ou 3.12 num ambiente virtual.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Instalar dependências:

```bash
pip install -r requirements.txt
```

## Modelos MediaPipe

Criar a pasta `Codigo/modelos/` e colocar nela:

- `face_landmarker.task` — modelo Face Landmarker.
- `hand_landmarker.task` — modelo Hand Landmarker.

Os modelos não são incluídos no projeto. Consultar a documentação oficial do
MediaPipe Tasks para obter os ficheiros compatíveis.

## Executar

A partir da pasta `Codigo`:

```bash
python main.py
```

Para selecionar outra webcam:

```bash
python main.py --camera 1
```

Teclas:
- `q`: sair;
- `s`: guardar uma captura em `Evidencias`;
- `d`: ligar/desligar informação de debug.

## Estado desta versão

Esta é a estrutura inicial do MVP. Já contém:
- captura de vídeo;
- deteção de face e mãos;
- classificação inicial das cinco poses da mão;
- confirmação temporal para reduzir falsos positivos;
- avatar provisório e suporte para PNG com canal alfa;
- registo JSON e captura de evidências.

Ainda falta desenvolver:
- reações visuais finais do avatar para F1–F4 e H1–H5;
- sprites e animações;
- classificação de gestos afinada com testes;
- módulos de corpo (B1–B5) e objetos YOLO (O1–O5);
- gravação de vídeo e interface final.

A classificação de gestos nesta versão é uma primeira aproximação geométrica:
deve ser testada com diferentes orientações da mão e condições de iluminação.
\n\n### Deteção facial (versão atualizada)\n\nO programa tenta reconhecer piscadelas, abertura da boca e rotação horizontal da cabeça. A mensagem do movimento aparece por baixo do avatar. A deteção depende da iluminação, distância à webcam e de o rosto estar visível.\n