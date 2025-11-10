"""
ATIVIDADE PRÁTICA - NLP 2025
Modelo de Classificação Supervisionado para Análise de Fake News
Dataset: Fake.Br Corpus (Português - modo local)
Aluno: Paulo Cesar Camargo | RU: 3836251
"""

# ======================================================
# IMPORTAÇÕES
# ======================================================
from pathlib import Path
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# ======================================================
# IDENTIFICADOR PESSOAL (RU)
# ======================================================
ru_3836251 = "3836251"

# ======================================================
# CONFIGURAÇÕES DE PASTAS
# ======================================================
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ======================================================
# STOPWORDS EM PORTUGUÊS
# ======================================================
nltk.download('stopwords', quiet=True)
stop_pt = set(stopwords.words('portuguese'))

# ======================================================
# LER ARQUIVOS DO CORPUS LOCAL (fake/true)
# ======================================================
def ler_textos(pasta: Path, rotulo: str):
    textos = []
    for arquivo in pasta.glob("*.txt"):
        with open(arquivo, "r", encoding="utf-8", errors="ignore") as f:
            textos.append({"texto": f.read(), "rotulo": rotulo})
    return textos

fake_dir = DATA_DIR / "fake"
true_dir = DATA_DIR / "true"

if not fake_dir.exists() or not true_dir.exists():
    raise FileNotFoundError(
        "As pastas 'fake' e 'true' não foram encontradas em data/. "
        "Baixe o corpus Fake.Br e copie essas pastas para data/."
    )

df_fake = pd.DataFrame(ler_textos(fake_dir, "FAKE"))
df_true = pd.DataFrame(ler_textos(true_dir, "REAL"))
df = pd.concat([df_fake, df_true]).reset_index(drop=True)

print("Total de textos:", len(df))
print(df["rotulo"].value_counts())

# ======================================================
# LIMPEZA DE TEXTO
# ======================================================
def limpar_texto(texto):
    texto = ''.join(ch.lower() if ch.isalnum() or ch.isspace() else ' ' for ch in str(texto))
    palavras = [p for p in texto.split() if p not in stop_pt and len(p) > 2]
    return ' '.join(palavras)

df["texto_limpo"] = df["texto"].apply(limpar_texto)

# ======================================================
# TREINO / TESTE
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    df["texto_limpo"], df["rotulo"], test_size=0.25, random_state=42, stratify=df["rotulo"]
)

# ======================================================
# TF-IDF + Naive Bayes
# ======================================================
vectorizer = TfidfVectorizer(ngram_range=(1,3), min_df=3, max_df=0.9)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

modelo = MultinomialNB()
modelo.fit(X_train_vec, y_train)

# ======================================================
# RESULTADOS
# ======================================================
y_pred = modelo.predict(X_test_vec)
acc = accuracy_score(y_test, y_pred)
print(f"\nAcurácia: {acc*100:.2f}%")
print("\nRelatório de classificação:\n", classification_report(y_test, y_pred))
print("Matriz de confusão:\n", confusion_matrix(y_test, y_pred))
print("Total de features:", len(vectorizer.get_feature_names_out()))

# ======================================================
# SALVAR RESUMO
# ======================================================
resumo_path = RESULTS_DIR / "resumo.txt"
resumo_path.write_text(
    f"RU: {ru_3836251}\n"
    f"Acurácia: {acc*100:.2f}%\n"
    f"Total de features: {len(vectorizer.get_feature_names_out())}\n"
    "Modelo: Multinomial Naive Bayes + TF-IDF (1-3 grams)\n"
    "Pré-processamento: limpeza, stopwords, TF-IDF\n",
    encoding="utf-8"
)
print("\nResumo salvo em:", resumo_path)

# ======================================================
# NUVENS DE PALAVRAS
# ======================================================
def adicionar_ru_na_imagem(path_img, texto_ru):
    img = Image.open(path_img)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    largura, altura = img.size
    draw.text((largura - 150, altura - 40), f"RU: {texto_ru}", fill="black", font=font)
    img.save(path_img)

for rotulo in ["REAL", "FAKE"]:
    textos = df[df["rotulo"] == rotulo]["texto_limpo"]
    texto_total = " ".join(textos)
    if not texto_total.strip():
        continue
    cor = "Greens" if rotulo == "REAL" else "Reds"
    nuvem = WordCloud(width=1000, height=600, background_color="white", colormap=cor).generate(texto_total)
    out_file = RESULTS_DIR / f"nuvem_{rotulo.lower()}.png"
    nuvem.to_file(out_file)
    adicionar_ru_na_imagem(out_file, ru_3836251)
    plt.figure(figsize=(10,5))
    plt.imshow(nuvem, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Nuvem de Palavras - {rotulo} (RU {ru_3836251})")
    plt.show()
    print(f"Nuvem {rotulo} salva em:", out_file)

print("\n✅ Processo finalizado com sucesso.")
