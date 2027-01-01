import time
from pathlib import Path

import streamlit as st
from PIL import Image

import inference as inf

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading the model (first visit only)…")
def get_session():
    return inf.load_session()


st.title("SurfaceGuard AI")
st.write("Pixel-level detection of four types of surface defects on steel strips.")
c1, c2, c3 = st.columns(3)
c1.metric("Model", "U-Net + MiT-B2")
c2.metric("5-fold ensemble, public LB", "0.72067")
c3.metric("This demo’s single model, public LB", "0.71554")

with st.sidebar:
    tta = st.toggle("Test-time augmentation (4 views)", value=True,
                    help="More stable, about four times slower.")
    alpha = st.slider("Mask opacity", 0.1, 0.9, 0.55)

upload = st.file_uploader("Upload a steel strip image (ideally 800 × 128)",
                          type=["png", "jpg", "jpeg"])
samples = sorted(p for p in (Path(__file__).parent / "samples").glob("*")
                 if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
source = upload
if samples and not upload:
    source = st.selectbox("Or try a sample", samples, format_func=lambda p: p.name)

if source:
    image = Image.open(source)
    if image.size != (inf.W, inf.H):
        st.warning("Image resized to 800 × 128. The model was only trained on steel "
                   "strips of that size, so other pictures give unreliable results.")
    gray = inf.prepare(image)
    session = get_session()
    start = time.perf_counter()
    with st.spinner("Running the model…"):
        probs, presence = inf.predict(session, gray, tta)
    seconds = time.perf_counter() - start
    masks = inf.postprocess(probs, presence)

    st.image(gray.astype("uint8"), caption="Input")
    st.image(inf.overlay(gray, masks, alpha),
             caption="Prediction: a red · b green · c blue · d yellow")
    st.caption(f"Inference time on CPU: {seconds:.2f} s")
    st.table([{"Defect": name,
               "Detected": "Yes" if mask.any() else "No",
               "Area (%)": f"{100 * mask.mean():.2f}",
               "Presence score": f"{score:.2f}"}
              for name, mask, score in zip(inf.CLASSES, masks, presence)])
    csv = "defect_type,mask_rle\n" + "".join(
        f"defect_{n},{inf.rle_encode(m)}\n" for n, m in zip(inf.CLASSES, masks))
    st.download_button("Download masks (RLE CSV)", csv, "masks.csv", "text/csv")

with st.expander("How it works and where it fails"):
    st.markdown(
        "- A MiT-B2 transformer encoder with a U-Net decoder, exported to ONNX.\n"
        "- Trained with grouped 5-fold cross-validation that keeps near-duplicate "
        "images in the same fold.\n"
        "- Defects a and b are rare and remain the weakest.\n"
        "- This is a student project, not a certified inspection system.")
