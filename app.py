"""Interface commune à l’import et à la capture."""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
NAMES = {"sunflowers": "Tournesol", "roses": "Rose", "tulips": "Tulipe",
         "daisy": "Marguerite", "dandelion": "Pissenlit"}
st.set_page_config(page_title="Flora · Reconnaissance florale", page_icon="🌻",
                   layout="centered")


@st.cache_resource
def load_assets():
    labels = json.loads((ROOT / "species_labels.json").read_text())
    model = tf.keras.models.load_model(ROOT / "best_plant_species_model.keras",
                                       compile=False)
    if model.output_shape[-1] != len(labels) or set(labels) != set(NAMES):
        raise ValueError("Classes incompatibles")
    return model, labels


st.markdown("""
<style>
.block-container {padding-top:3.8rem;max-width:44rem;padding-bottom:2rem}
h1 {font-family:Georgia,serif!important;font-weight:500!important}
[data-testid="stImage"] img {max-height:32vh;object-fit:contain;border-radius:14px}
.kicker {font-size:.75rem;font-weight:700;letter-spacing:.18em;color:#38674d}
</style>
<div class="kicker">FLORA　 /　 HERBIER VISUEL</div>
""", unsafe_allow_html=True)
st.title("Quelle est cette fleur ?")
st.caption("Marguerite · Pissenlit · Rose · Tournesol · Tulipe")
source = st.radio("Source", ["Importer une image", "Prendre une photo"],
                  label_visibility="collapsed")
st.caption("Centrez une seule fleur. L’image est envoyée au serveur pour analyse. "
           "Évitez toute photo personnelle.")
if source == "Importer une image":
    photo = st.file_uploader("Image JPG ou PNG", type=["jpg", "jpeg", "png"],
                             label_visibility="collapsed")
else:
    st.info("Autorisez la caméra sur HTTPS ou localhost. En cas de refus, "
            "modifiez les permissions du site ou choisissez « Importer une image ».")
    photo = st.camera_input("Photographiez la fleur", label_visibility="collapsed")

if photo is None:
    st.stop()
try:
    with Image.open(photo) as raw:
        if raw.format not in ("JPEG", "PNG") or raw.width * raw.height > 25000000:
            raise ValueError()
        image = ImageOps.exif_transpose(raw).convert("RGB")
except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
    st.error("Image illisible ou trop grande. Essayez un JPG ou PNG de 25 Mpx maximum.")
    st.stop()

with st.spinner("Analyse de la fleur…"):
    model, labels = load_assets()
    resized = image.resize((160, 160), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    probabilities = model([batch], training=False).numpy()[0]
    top = np.argsort(-probabilities)[:3]
    best = top[0]

st.subheader(f"{NAMES[labels[best]]} · {probabilities[best]:.1%}")
if probabilities[best] < .6:
    st.warning("Faible confiance. La photo peut être floue ou hors des cinq classes.")
image.thumbnail((960, 960))
st.image(image, width="stretch")
st.markdown("**Trois prédictions les plus probables**")
for i in top:
    st.progress(float(probabilities[i]), text=f"{NAMES[labels[i]]}　{probabilities[i]:.1%}")
st.caption("Le modèle choisit toujours parmi cinq classes, même sans fleur. "
           "Les trois scores affichés peuvent totaliser moins de 100 %.")
