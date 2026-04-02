import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer

# -----------------------------
# BASE DE CONOCIMIENTO
# -----------------------------
BASE_CONOCIMIENTO = [
    ("¿Cómo pago la matrícula?", "Puedes revisar el valor en el portal académico."),
    ("¿Dónde veo mis notas?", "Las notas están en el sistema académico."),
    ("Olvidé mi contraseña", "Puedes restablecerla en la plataforma."),
]

UMBRAL_SIMILITUD = 0.3

# -----------------------------
# CARGAR MODELO (IA)
# -----------------------------
@st.cache_resource
def cargar_modelo():
    return SentenceTransformer("all-MiniLM-L6-v2")

modelo = cargar_modelo()

# -----------------------------
# PREPARAR BASE (EMBEDDINGS)
# -----------------------------
preguntas = [p for p, _ in BASE_CONOCIMIENTO]
vectores = modelo.encode(preguntas, normalize_embeddings=True)

# -----------------------------
# INTERFAZ WEB
# -----------------------------
st.title("🤖 Chatbot híbrido (Menú + IA)")
st.markdown("Selecciona una opción o escribe tu pregunta")

# -----------------------------
# MENÚ (OPCIONES NUMERADAS)
# -----------------------------
st.subheader("📋 Menú de opciones")

opcion = st.radio(
    "Selecciona una opción:",
    [
        "1. Matrícula",
        "2. Notas",
        "3. Contraseña",
        "4. Pregunta libre (IA)"
    ]
)

# -----------------------------
# RESPUESTAS DEL MENÚ
# -----------------------------
if opcion == "1. Matrícula":
    st.success("Puedes consultar el valor en el portal académico.")

elif opcion == "2. Notas":
    st.success("Puedes ver tus notas en el sistema académico.")

elif opcion == "3. Contraseña":
    st.success("Puedes restablecer tu contraseña en la plataforma.")

# -----------------------------
# IA (PREGUNTA LIBRE)
# -----------------------------
elif opcion == "4. Pregunta libre (IA)":

    mensaje = st.text_input("Escribe tu pregunta:")

    if mensaje:
        vector_usuario = modelo.encode([mensaje], normalize_embeddings=True)[0]

        sims = np.dot(vectores, vector_usuario)
        idx = int(np.argmax(sims))
        score = float(sims[idx])

        pregunta_base, respuesta = BASE_CONOCIMIENTO[idx]

        if score < UMBRAL_SIMILITUD:
            st.warning("No encontré una respuesta clara.")
        else:
            st.success(respuesta)
            st.caption(f"Coincidencia con: '{pregunta_base}' (similitud: {score:.2f})")