import cv2
import numpy as np
from pathlib import Path
import argparse
import json

# Diretórios principais
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_faces"
MODEL_PATH = BASE_DIR / "modelo_lbph.yml"
LABELS_PATH = BASE_DIR / "labels.json"


def criar_detector_faces(cascade_path=None):
    """
    Cria o detector de rostos baseado em Haar Cascade.
    """
    if cascade_path is None:
        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError(f"Não foi possível carregar o arquivo de cascade em {cascade_path}")
    return face_cascade


def capturar_imagens(args):
    """
    Modo 'coletar': captura imagens do rosto de uma pessoa pela webcam.
    """
    DATA_DIR.mkdir(exist_ok=True)
    pessoa_dir = DATA_DIR / args.pessoa
    pessoa_dir.mkdir(exist_ok=True)

    face_cascade = criar_detector_faces(args.cascade)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir a câmera. Verifique permissões do macOS e índice da câmera.")

    existente = len(list(pessoa_dir.glob("*.png")))
    contador = existente

    print("Pressione 'c' para capturar uma imagem do rosto, 'q' para sair.")
    while contador < args.num_imagens:
        ret, frame = cap.read()
        if not ret:
            print("Falha ao ler frame da câmera.")
            break

        # Espelho para ficar mais natural
        frame_flipped = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=args.scale_factor,
            minNeighbors=args.min_neighbors,
            minSize=(80, 80)
        )

        # Desenha retângulos e um "landmark" simples (centro do rosto)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame_flipped, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame_flipped, (cx, cy), 3, (255, 0, 0), -1)

        texto_param = (
            f"scale={args.scale_factor:.2f} "
            f"minNeighbors={args.min_neighbors} "
            f"imagens={contador}/{args.num_imagens}"
        )
        cv2.putText(frame_flipped, texto_param, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Captura de rostos", frame_flipped)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and len(faces) > 0:
            # Usa o maior rosto detectado (caso tenha mais de um)
            (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
            roi = gray[y:y + h, x:x + w]
            roi_resized = cv2.resize(roi, (160, 160))
            img_path = pessoa_dir / f"{args.pessoa}_{contador:03d}.png"
            cv2.imwrite(str(img_path), roi_resized)
            contador += 1
            print(f"Imagem salva em {img_path}")

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Captura finalizada.")


def treinar_modelo(args):
    """
    Modo 'treinar': lê as imagens em data_faces/ e treina um modelo LBPH.
    """
    if not DATA_DIR.exists():
        raise RuntimeError(f"Diretório de dados {DATA_DIR} não existe. Execute o modo 'coletar' antes.")

    faces = []
    labels = []
    label_por_id = {}

    current_id = 0
    for pessoa_dir in sorted(DATA_DIR.iterdir()):
        if not pessoa_dir.is_dir():
            continue
        nome = pessoa_dir.name
        label_por_id[current_id] = nome

        for img_path in pessoa_dir.glob("*.png"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            labels.append(current_id)
        current_id += 1

    if not faces:
        raise RuntimeError("Nenhuma imagem encontrada para treinamento.")

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=args.radius,
        neighbors=args.lbph_neighbors,
        grid_x=args.grid_x,
        grid_y=args.grid_y,
        threshold=args.threshold
    )

    recognizer.train(faces, np.array(labels))
    recognizer.write(str(MODEL_PATH))

    # Salva dicionário id -> nome (chaves viram strings no JSON)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(label_por_id, f, ensure_ascii=False, indent=2)

    print(f"Modelo treinado com {len(faces)} imagens de {len(label_por_id)} pessoa(s).")
    print(f"Modelo salvo em {MODEL_PATH}")
    print(f"Labels salvos em {LABELS_PATH}")


def reconhecer_tempo_real(args):
    """
    Modo 'reconhecer': usa o modelo LBPH treinado para reconhecer rostos pela webcam.
    """
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise RuntimeError("Modelo ou arquivo de labels não encontrado. Execute o modo 'treinar' antes.")

    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        label_por_id = json.load(f)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    recognizer.setThreshold(args.threshold)

    face_cascade = criar_detector_faces(args.cascade)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir a câmera.")

    print("Pressione 'q' para sair.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Falha ao ler frame da câmera.")
            break

        frame_flipped = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=args.scale_factor,
            minNeighbors=args.min_neighbors,
            minSize=(80, 80)
        )

        for (x, y, w, h) in faces:
            roi = gray[y:y + h, x:x + w]
            roi_resized = cv2.resize(roi, (160, 160))

            label_id, confidence = recognizer.predict(roi_resized)
            chave = str(label_id)

            if confidence <= args.threshold and chave in label_por_id:
                nome = label_por_id[chave]
                texto = f"{nome} ({confidence:.1f})"
                cor = (0, 255, 0)  # verde → reconhecido
            else:
                texto = f"Desconhecido ({confidence:.1f})"
                cor = (0, 0, 255)  # vermelho → não reconhecido

            cv2.rectangle(frame_flipped, (x, y), (x + w, y + h), cor, 2)
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame_flipped, (cx, cy), 3, (255, 0, 0), -1)

            cv2.putText(frame_flipped, texto, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

        texto_param = (
            f"scale={args.scale_factor:.2f} "
            f"minNeighbors={args.min_neighbors} "
            f"thr={args.threshold}"
        )
        cv2.putText(frame_flipped, texto_param, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Reconhecimento facial (LBPH)", frame_flipped)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Aplicação local de reconhecimento facial usando OpenCV + Haar Cascade + LBPH."
    )
    subparsers = parser.add_subparsers(dest="modo", required=True)

    # parâmetros comuns aos modos que usam câmera
    def add_comuns(p):
        p.add_argument("--camera", type=int, default=0,
                       help="Índice da câmera (default: 0).")
        p.add_argument("--scale-factor", type=float, default=1.1,
                       help="Parâmetro scaleFactor do Haar Cascade (default: 1.1).")
        p.add_argument("--min-neighbors", type=int, default=5,
                       help="Parâmetro minNeighbors do Haar Cascade (default: 5).")
        p.add_argument("--cascade", type=str, default=None,
                       help="Caminho para um arquivo .xml de cascade customizado (opcional).")

    # ----- subcomando: coletar -----
    p_coletar = subparsers.add_parser("coletar",
                                      help="Coletar imagens do rosto de uma pessoa.")
    add_comuns(p_coletar)
    p_coletar.add_argument("--pessoa", required=True,
                           help="Nome/ID da pessoa (será usado como pasta).")
    p_coletar.add_argument("--num-imagens", type=int, default=30,
                           help="Número de imagens a capturar (default: 30).")
    p_coletar.set_defaults(func=capturar_imagens)

    # ----- subcomando: treinar -----
    p_treinar = subparsers.add_parser("treinar",
                                      help="Treinar o modelo LBPH com as imagens coletadas.")
    p_treinar.add_argument("--radius", type=int, default=1,
                           help="Raio do LBPH (default: 1).")
    p_treinar.add_argument("--lbph-neighbors", type=int, default=8,
                           help="Vizinhos do LBPH (default: 8).")
    p_treinar.add_argument("--grid-x", type=int, default=8,
                           help="Grid X do LBPH (default: 8).")
    p_treinar.add_argument("--grid-y", type=int, default=8,
                           help="Grid Y do LBPH (default: 8).")
    p_treinar.add_argument("--threshold", type=float, default=80.0,
                           help="Limite de confiança do LBPH (menor = melhor, default: 80.0).")
    p_treinar.set_defaults(func=treinar_modelo)

    # ----- subcomando: reconhecer -----
    p_reconhecer = subparsers.add_parser("reconhecer",
                                         help="Reconhecimento facial em tempo real.")
    add_comuns(p_reconhecer)
    p_reconhecer.add_argument("--threshold", type=float, default=80.0,
                              help="Limite de confiança do LBPH (menor = melhor, default: 80.0).")
    p_reconhecer.set_defaults(func=reconhecer_tempo_real)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Garante que a versão do OpenCV instalada tem o módulo cv2.face
    if not hasattr(cv2, "face"):
        raise SystemExit(
            "Sua instalação do OpenCV não possui o módulo 'cv2.face'.\n"
            "Instale a versão com contribuições extras:\n"
            "  pip install opencv-contrib-python\n"
        )

    args.func(args)


if __name__ == "__main__":
    main()
