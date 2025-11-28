# Reconhecimento Facial Local (OpenCV + LBPH)

Aplicação **100% local** em Python que detecta rostos com Haar Cascade e identifica usuários com o algoritmo **LBPH** utilizando OpenCV. Nenhuma imagem sai do computador, o que facilita testes em ambientes sem internet.

## Integrantes

- Gabriel Mediotti Marques – RM 552632
- Jó Sales – RM 552679
- Miguel Garcez de Carvalho – RM 553768
- Vinicius Souza e Silva – RM 552781

## Sumário

- [Visão Geral](#visão-geral)
- [Requisitos](#requisitos)
- [Instalação](#instalação)
- [Como Usar](#como-usar)
- [Parâmetros Importantes](#parâmetros-importantes)
- [Estrutura de Pastas](#estrutura-de-pastas)
- [Limitações e Próximos Passos](#limitações-e-próximos-passos)
- [Nota Ética](#nota-ética)
- [Integrantes](#integrantes)

## Visão Geral

1. **Coletar rostos** de cada pessoa via webcam (armazenados em `data_faces/<pessoa>`).
2. **Treinar o modelo LBPH** com as imagens coletadas para gerar `modelo_lbph.yml` e `labels.json`.
3. **Reconhecer em tempo real** o rosto que estiver diante da câmera, mostrando o nome previsto e a confiança.

## Requisitos

- Python 3.10+ (recomendado).
- Webcam acessível pelo OpenCV.
- Dependências listadas em `requirements.txt` (OpenCV contrib, NumPy, etc.).

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Se estiver no Windows PowerShell troque o comando de ativação para `.\.venv\Scripts\Activate.ps1`.

## Como Usar

| Etapa | Comando | Descrição |
| --- | --- | --- |
| Coletar imagens | `python3 face_app.py coletar --pessoa <nome>` | Captura N fotos (default: 50) por pessoa e salva em `data_faces/<nome>`. |
| Treinar modelo | `python3 face_app.py treinar` | Varre todas as pastas dentro de `data_faces/`, treina o LBPH e salva pesos/labels. |
| Reconhecer ao vivo | `python3 face_app.py reconhecer` | Abre a webcam, detecta rostos e identifica quem é com base no modelo treinado. |

### Opções úteis

- `--scale-factor` e `--min-neighbors`: refinam a detecção da Haar Cascade (default 1.1 / 5).
- `--radius`, `--lbph-neighbors`, `--grid-x`, `--grid-y`, `--threshold`: configuram o LBPH (ver tabelas abaixo).
- `--samples`: define quantas imagens coletar por pessoa.

## Parâmetros Importantes

### Haar Cascade (detecção)

| Flag | Default | Impacto |
| --- | --- | --- |
| `--scale-factor` | 1.1 | Reduz a imagem em pirâmide; valores menores = busca mais detalhada porém mais lenta. |
| `--min-neighbors` | 5 | Controla falsos positivos; valores baixos deixam o detector mais sensível. |

### LBPH (reconhecimento)

| Flag | Default | Impacto |
| --- | --- | --- |
| `--radius` | 1 | Define o raio circular para o histograma local. |
| `--lbph-neighbors` | 8 | Número de pontos amostrados no entorno do pixel. |
| `--grid-x` / `--grid-y` | 8 / 8 | Fatiam a imagem em grades; aumentar pode capturar mais detalhes, porém aumenta o custo. |
| `--threshold` | 80.0 | Valor máximo de distância para considerar o rosto reconhecido; menores são mais exigentes. |

## Estrutura de Pastas

```text
.
├── face_app.py          # CLI principal com comandos coletar/treinar/reconhecer
├── data_faces/
│   └── <pessoa>/        # Fotos coletadas por usuário
├── modelo_lbph.yml      # Arquivo gerado após o treinamento
├── labels.json          # Mapa id -> nome salvo no treinamento
├── requirements.txt
└── README.md
```

## Limitações e Próximos Passos

- Sensível à iluminação, ângulo e expressão; recomenda-se padronizar a coleta.
- Base de dados pequena não generaliza para múltiplas pessoas.
- Não detecta spoofing (foto em celular ainda passa como rosto válido).
- Próximas melhorias sugeridas:
  - Testar embeddings faciais (FaceNet, ArcFace) + classificadores mais robustos.
  - Aplicar pré-processamentos (equalização de histograma, alinhamento).
  - Expor interface gráfica para cadastro/remoção de usuários.
  - Incluir verificação de vivacidade (movimento, piscada, profundidade).

## Nota Ética

Este projeto tem fins exclusivamente acadêmicos. Toda coleta de imagens deve acontecer com consentimento informado e armazenamento local. Não utilize o sistema para vigilância ou decisões automatizadas que possam afetar direitos de terceiros. Reconhecimento facial possui vieses intrínsecos; em cenários reais é indispensável conduzir avaliações de impacto, auditorias independentes e prover mecanismos de contestação para os usuários.