import streamlit as st
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="EcoSort | Smart Recycling Assistant",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# 2. ILLUSTRATIONS (inline SVG, no image files needed)
# ---------------------------------------------------------
LEAF_BRANCH = """
<svg viewBox="0 0 120 220" xmlns="http://www.w3.org/2000/svg">
  <path d="M60 215 C58 160 62 100 60 10" stroke="#6f8f66" stroke-width="3" fill="none"/>
  <g fill="#9bb592">
    <ellipse cx="38" cy="40" rx="22" ry="9" transform="rotate(-35 38 40)"/>
    <ellipse cx="82" cy="62" rx="22" ry="9" transform="rotate(35 82 62)"/>
    <ellipse cx="36" cy="90" rx="24" ry="10" transform="rotate(-30 36 90)"/>
    <ellipse cx="84" cy="115" rx="24" ry="10" transform="rotate(30 84 115)"/>
    <ellipse cx="36" cy="142" rx="24" ry="10" transform="rotate(-28 36 142)"/>
    <ellipse cx="84" cy="168" rx="22" ry="9" transform="rotate(28 84 168)"/>
  </g>
  <ellipse cx="60" cy="14" rx="9" ry="18" fill="#7f9d76"/>
</svg>
"""


def bin_svg(x, color, lid):
    return f"""
    <g transform="translate({x},0)">
      <rect x="4" y="18" width="92" height="16" rx="5" fill="{lid}"/>
      <path d="M10 34 H90 L84 150 H16 Z" fill="{color}"/>
      <rect x="22" y="150" width="14" height="10" rx="3" fill="#333"/>
      <rect x="64" y="150" width="14" height="10" rx="3" fill="#333"/>
      <text x="50" y="108" font-size="44" text-anchor="middle" fill="white">♻</text>
    </g>"""


BINS = f"""
<svg viewBox="0 0 440 165" xmlns="http://www.w3.org/2000/svg">
  {bin_svg(0, "#3f8a3a", "#2f6e2b")}
  {bin_svg(110, "#2d6fc1", "#225a9f")}
  {bin_svg(220, "#f2c230", "#d6a614")}
  {bin_svg(330, "#9a5a32", "#7c4423")}
</svg>
"""

# Markdown treats indented lines as code, so keep each SVG on one line
LEAF_BRANCH = " ".join(LEAF_BRANCH.split())
BINS = " ".join(BINS.split())

# ---------------------------------------------------------
# 3. DESIGN
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Caveat:wght@500;700&family=Nunito:wght@400;600;700;800&display=swap');

    :root {
        --forest: #234a2f;
        --green: #3f7a45;
        --sage: #e6eddc;
        --cream: #fbf6ec;
        --card: #fffdf8;
        --ink: #26352b;
        --muted: #6f7d70;
        --line: #e8e2d2;
    }

    .stApp {
        background: var(--cream);
        color: var(--ink);
        font-family: 'Nunito', sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }

    .block-container {
        max-width: 1240px;
        padding-top: 2.6rem;
        padding-bottom: 1rem;
    }

    p, label, li { color: var(--ink); }

    /* ---------- Top bar ---------- */
    .topbar {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 0.1rem;
    }
    .logo-icon { font-size: 1.8rem; line-height: 1; }
    .logo-text {
        font-family: 'Caveat', cursive;
        font-size: 2.1rem;
        font-weight: 700;
        color: var(--forest);
        line-height: 1;
    }
    .logo-heart { font-family: 'Caveat', cursive; font-size: 2rem; color: var(--forest); }

    /* ---------- Navigation pills (top right) ---------- */
    .nav-marker { display: none; }
    div[data-testid="stColumn"]:has(.nav-marker) [data-testid="stHorizontalBlock"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 999px;
        padding: 6px;
        box-shadow: 0 2px 10px rgba(35, 74, 47, 0.06);
    }
    div[data-testid="stColumn"]:has(.nav-marker) button {
        border-radius: 999px !important;
        border: 0 !important;
        background: transparent;
        color: var(--forest) !important;
        font-weight: 700;
        min-height: 2.6rem;
        transition: background 0.15s ease;
    }
    div[data-testid="stColumn"]:has(.nav-marker) button:hover {
        background: var(--sage) !important;
    }
    div[data-testid="stColumn"]:has(.nav-marker) button[kind="primary"],
    div[data-testid="stColumn"]:has(.nav-marker) button[data-testid="stBaseButton-primary"] {
        background: var(--forest) !important;
        color: white !important;
    }
    div[data-testid="stColumn"]:has(.nav-marker) button p { font-weight: 700; font-size: 1rem; }
    div[data-testid="stColumn"]:has(.nav-marker) button[kind="primary"] *,
    div[data-testid="stColumn"]:has(.nav-marker) button[data-testid="stBaseButton-primary"] * { color: white !important; }
    /* Popover panels */
    div[data-testid="stPopoverBody"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 16px;
        min-width: 340px;
    }
    div[data-testid="stPopoverBody"] h4 { color: var(--forest); }

    /* ---------- Hero ---------- */
    .hero {
        position: relative;
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 1rem;
        background: linear-gradient(110deg, #f8efdf 0%, #eef1e2 100%);
        border-radius: 28px;
        padding: 1.2rem 2rem 0 2rem;
        margin: 0.6rem 0 1.1rem 0;
        overflow: hidden;
    }
    .hero-text { padding-bottom: 1.1rem; z-index: 1; }
    .hero-title {
        font-family: 'Caveat', cursive;
        font-size: clamp(2.4rem, 4vw, 3.4rem);
        font-weight: 700;
        color: var(--forest);
        line-height: 1;
    }
    .hero-sub {
        font-family: 'Caveat', cursive;
        font-size: 1.5rem;
        color: #3c4d40;
        margin-top: 0.2rem;
    }
    .hero-art { display: flex; align-items: flex-end; gap: 0; z-index: 1; }
    .hero-art .bins { width: 250px; }
    .hero-art .leaf { width: 50px; margin-bottom: -10px; }
    .hero .leaf-left {
        position: absolute; left: -18px; bottom: -30px; width: 70px; opacity: 0.55;
        transform: rotate(18deg);
    }

    /* ---------- Upload box ---------- */
    .upload-head {
        text-align: center;
        margin-bottom: 0.4rem;
    }
    .upload-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: var(--forest);
    }
    .upload-sub { color: var(--muted); font-size: 0.95rem; margin-bottom: 0.6rem; }

    div[data-testid="stFileUploader"] {
        background: var(--card);
        border: 2px dashed #b9c7ad;
        border-radius: 22px;
        padding: 0.8rem 1rem;
    }
    div[data-testid="stFileUploader"] section { background: transparent; border: 0; }
    div[data-testid="stFileUploader"] button {
        background: var(--forest) !important;
        color: white !important;
        border-radius: 999px !important;
        border: 0 !important;
        padding: 0.5rem 1.4rem !important;
        font-weight: 700;
    }

    /* ---------- Result cards ---------- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--card);
        border-radius: 14px !important;
        border: 1px solid var(--line) !important;
        box-shadow: none;
    }
    .badge {
        display: inline-block;
        background: transparent;
        color: var(--green);
        border: 1px solid var(--green);
        font-weight: 700;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        border-radius: 4px;
        padding: 0.25rem 0.8rem;
        margin-bottom: 0.5rem;
    }
    .pred-name {
        font-family: 'Caveat', cursive;
        font-size: 3rem;
        font-weight: 700;
        color: var(--forest);
        line-height: 1;
    }
    .pred-conf { font-size: 1.15rem; margin: 0.3rem 0 0.4rem 0; }
    .bin-box {
        display: flex;
        gap: 1rem;
        align-items: center;
        background: var(--sage);
        border-radius: 18px;
        padding: 0.8rem 1rem;
        margin-top: 0.7rem;
        margin-bottom: 0.8rem;
    }
    .bin-icon { font-size: 2.8rem; color: var(--green); }
    .bin-title { font-weight: 800; font-size: 1.15rem; color: var(--forest); }
    .bin-text { color: #3c4d40; line-height: 1.5; margin: 0.2rem 0 0 0; }

    .tips-title { font-weight: 800; font-size: 1.2rem; color: var(--forest); margin-bottom: 0.6rem; }
    .tip {
        display: flex; gap: 0.6rem; align-items: flex-start;
        margin: 0.55rem 0; line-height: 1.45;
    }
    .tip-check {
        flex: 0 0 22px; height: 22px; border-radius: 50%;
        background: transparent; color: var(--green); border: 1.5px solid var(--green);
        font-size: 0.8rem; font-weight: 800;
        display: flex; align-items: center; justify-content: center;
    }
    .signature {
        font-family: 'Caveat', cursive;
        font-size: 1.7rem;
        color: #7a3b3f;
        transform: rotate(-6deg);
        margin-top: 1.2rem;
        text-align: center;
        line-height: 1.1;
    }
    .note {
        background: #f5efe2;
        border-left: 4px solid #c9a66b;
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        color: #65543d;
        font-size: 0.88rem;
        margin-top: 0.8rem;
    }

    /* ---------- Did you know banner ---------- */
    .fact {
        display: flex; align-items: center; gap: 0.8rem;
        background: var(--sage);
        border-radius: 10px;
        padding: 0.8rem 1.2rem;
        margin: 0.6rem 0 0 0;
        font-size: 0.98rem;
    }
    .fact b { color: var(--forest); }

    /* ---------- Info pages ---------- */
    .info-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 1.3rem 1.5rem;
        height: 100%;
        margin-bottom: 1rem;
    }
    .info-card h4 { color: var(--forest); font-weight: 800; margin: 0.3rem 0 0.4rem 0; }
    .info-emoji { font-size: 2.2rem; }

    .empty {
        text-align: center;
        padding: 3rem 1.6rem;
        border: 1px solid var(--line);
        border-radius: 14px;
        background: var(--card);
        color: var(--muted);
    }
    .empty .big { font-size: 2.4rem; }
    .empty .t { font-family: 'Caveat', cursive; font-size: 2rem; color: var(--forest); }

    .footer {
        text-align: center;
        color: var(--muted);
        font-size: 0.85rem;
        padding-top: 0.8rem;
        border-top: 1px solid var(--line);
        margin-top: 1rem;
    }

    /* Green progress bars (newer and older Streamlit markup) */
    [data-testid="stProgressBarTrack"] > div,
    [data-testid="stProgress"] > div > div > div > div { background-color: var(--green) !important; }

    @media (max-width: 900px) {
        .hero { flex-direction: column; align-items: flex-start; }
        .hero-art .bins { width: 260px; }
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 4. MODEL SETTINGS
# ---------------------------------------------------------
MODEL_PATH = "models/mobilenetv2_trashnet.pth"
CLASSES = ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]

# General Swedish sorting guidance. The exact collection method
# can vary by municipality and by the type of item.
DISPOSAL_GUIDE = {
    "Cardboard": {
        "bin": "Paper packaging collection",
        "icon": "📦",
        "where": "Sort clean cardboard packaging with paper packaging.",
        "tips": [
            "Flatten the box to save space.",
            "Remove food residue and loose contents.",
            "Separate materials where possible."
        ],
        "note": "This advice is for cardboard packaging. Other paper products may have a different collection point.",
        "fact": "Cardboard fibres can be recycled into new boxes several times."
    },
    "Glass": {
        "bin": "Glass packaging collection",
        "icon": "🍾",
        "where": "Sort glass bottles and jars at a glass packaging collection point.",
        "tips": [
            "Empty the bottle or jar.",
            "Separate coloured and clear glass where required.",
            "Remove caps and lids and sort them by material."
        ],
        "note": "Drinking glasses, mirrors, ceramics and window glass are not glass packaging.",
        "fact": "Glass can be recycled again and again without losing quality."
    },
    "Metal": {
        "bin": "Metal packaging collection",
        "icon": "🥫",
        "where": "Sort metal packaging, such as food tins and aluminium cans, in the metal packaging collection.",
        "tips": [
            "Empty the packaging.",
            "Let it drain if it contains liquid.",
            "Follow local instructions for larger metal objects."
        ],
        "note": "This guidance is for metal packaging, not batteries, electronics or other metal products.",
        "fact": "Recycling aluminium uses far less energy than making new aluminium from ore."
    },
    "Paper": {
        "bin": "Paper or paper packaging collection",
        "icon": "📰",
        "where": "Newspapers and paper packaging can have separate collection streams, so check which one your item is.",
        "tips": [
            "Keep paper clean and dry.",
            "Flatten paper packaging where possible.",
            "Check local instructions for coated paper."
        ],
        "note": "The model predicts a broad paper category. It cannot tell newspaper from paper packaging.",
        "fact": "Paper fibres can typically be recycled around five to seven times."
    },
    "Plastic": {
        "bin": "Plastic packaging collection",
        "icon": "🧴",
        "where": "Sort plastic packaging, such as bottles, tubs and wrappers, in the plastic packaging collection.",
        "tips": [
            "Empty the packaging.",
            "Scrape out food residue; it does not need to be spotless.",
            "Separate parts made from different materials."
        ],
        "note": "This guidance is for plastic packaging, not all objects made of plastic.",
        "fact": "Recycling plastic helps reduce pollution and saves fossil raw materials."
    },
    "Trash": {
        "bin": "Residual waste — check first",
        "icon": "🗑️",
        "where": "If the item cannot be reused or recycled, it may belong in residual waste.",
        "tips": [
            "Check whether the item can be recycled separately.",
            "Take batteries and electronics to a collection point.",
            "Take hazardous waste to an approved collection point."
        ],
        "note": "A Trash prediction does not confirm the item belongs in residual waste. Check local guidance.",
        "fact": "Reducing and reusing come before recycling in the waste hierarchy."
    }
}


@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASSES)
    )
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------
# 5. IMAGE PREPROCESSING AND PREDICTION
# ---------------------------------------------------------
weights = MobileNet_V2_Weights.DEFAULT
preprocess = weights.transforms()


def predict_image(model, image):
    """Return predicted class, confidence and all class probabilities."""
    image_tensor = preprocess(image.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(image_tensor), dim=1)
        predicted_index = torch.argmax(probabilities, dim=1).item()

    predicted_class = CLASSES[predicted_index]
    confidence = probabilities[0][predicted_index].item()
    all_probabilities = {
        name: probabilities[0][i].item() for i, name in enumerate(CLASSES)
    }
    return predicted_class, confidence, all_probabilities


# ---------------------------------------------------------
# 6. HEADER: logo + navigation, then banner
# ---------------------------------------------------------
logo_col, nav_col = st.columns([1, 1.3], vertical_alignment="center")

with logo_col:
    st.markdown(
        '<div class="topbar"><div class="logo-icon">♻️</div>'
        '<div class="logo-text">EcoSort</div></div>',
        unsafe_allow_html=True
    )

with nav_col:
    st.markdown('<div class="nav-marker"></div>', unsafe_allow_html=True)
    home_c, learn_c, tips_c, about_c = st.columns(4, gap="small")

    with home_c:
        st.button("Home", icon=":material/home:", type="primary",
                  width="stretch", key="nav_home")

    with learn_c:
        with st.popover("Learn", icon=":material/menu_book:", width="stretch"):
            st.markdown("#### The six waste categories")
            for name in CLASSES:
                g = DISPOSAL_GUIDE[name]
                st.markdown(f"**{name}**  \n{g['bin']}")

    with tips_c:
        with st.popover("Tips", icon=":material/eco:", width="stretch"):
            st.markdown(
                """
                #### Everyday sorting tips
                - **Empty, don't scrub.** Packaging should be empty, not spotless.
                - **Flatten it.** Flat boxes save space.
                - **Separate materials.** Lids and windows go in their own bins.
                - **Batteries and electronics** go to a collection point.
                - **Hazardous waste** goes to a recycling centre.
                - **Check locally.** Rules vary between municipalities.
                """
            )

    with about_c:
        with st.popover("About", icon=":material/info:", width="stretch"):
            st.markdown(
                """
                #### About EcoSort
                A student machine learning project. A **MobileNetV2** model,
                trained with transfer learning on the **TrashNet** dataset,
                sorts a photo into six categories.

                **Limitations:** the model only knows these six categories,
                and TrashNet photos show single items on plain backgrounds,
                so busy real-world photos are harder. Sorting guidance is
                general and based on Swedish practice.
                """
            )

st.markdown(
    f"""
    <div class="hero">
        <div class="leaf-left">{LEAF_BRANCH}</div>
        <div class="hero-text">
            <div class="hero-title">Don't guess. Just sort!</div>
            <div class="hero-sub">Snap it. Identify it. Recycle it the right way.</div>
        </div>
        <div class="hero-art">
            <div class="leaf">{LEAF_BRANCH}</div>
            <div class="bins">{BINS}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# 7. UPLOAD (left) + RESULT (right)
# ---------------------------------------------------------
left, right = st.columns([1, 1.6], gap="large")

with left:
    st.markdown(
        '<div class="upload-title">What are you throwing away?</div>'
        '<div class="upload-sub">Upload a photo and let AI help you sort it.</div>',
        unsafe_allow_html=True
    )
    uploaded_files = st.file_uploader(
        "Upload one or more waste images (JPG, JPEG or PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    selected_file = None
    if uploaded_files:
        if len(uploaded_files) > 1:
            names = [f.name for f in uploaded_files]
            chosen = st.selectbox("Show result for", names)
            selected_file = uploaded_files[names.index(chosen)]
        else:
            selected_file = uploaded_files[0]

        image = Image.open(selected_file).convert("RGB")
        st.image(image, caption=selected_file.name, width="stretch")

with right:
    if selected_file is None:
        st.markdown(
            """
            <div class="empty">
                <div class="t">Ready when you are</div>
                Upload a photo on the left to find out how to sort it.
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        try:
            model = load_model()
        except FileNotFoundError:
            st.error(
                f"Model file not found: `{MODEL_PATH}`. "
                "Please check that your trained model is in the models folder."
            )
            st.stop()
        except Exception as error:
            st.error(f"Could not load the model. Details: {error}")
            st.stop()

        try:
            with st.spinner("Looking at your item..."):
                predicted_class, confidence, all_probabilities = predict_image(
                    model, image
                )
            guide = DISPOSAL_GUIDE[predicted_class]

            with st.container(border=True):
                name_col, tip_col = st.columns([1.15, 1], gap="large")

                with name_col:
                    st.markdown(
                        f"""
                        <span class="badge">Identified</span>
                        <div class="pred-name">{predicted_class}</div>
                        <div class="pred-conf">Confidence: <b>{confidence:.1%}</b></div>
                        """,
                        unsafe_allow_html=True
                    )
                    st.progress(confidence)
                    st.markdown(
                        f"""
                        <div class="bin-box">
                            <div>
                                <div class="bin-title">{guide["bin"]}</div>
                                <p class="bin-text">{guide["where"]}</p>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with tip_col:
                    tips_html = "".join(
                        f'<div class="tip"><span class="tip-check">✓</span>{tip}</div>'
                        for tip in guide["tips"]
                    )
                    st.markdown(
                        f"""
                        <div class="tips-title">Before you throw it away</div>
                        {tips_html}
                        <div class="note">{guide["note"]}</div>
                        """,
                        unsafe_allow_html=True
                    )

                if confidence < 0.60:
                    st.warning(
                        "The model is not very sure about this one. "
                        "Please check the item and the sorting rules yourself."
                    )

                with st.expander("How sure is the model? All six categories"):
                    for name, prob in sorted(
                        all_probabilities.items(), key=lambda x: x[1], reverse=True
                    ):
                        st.write(f"**{name}**: {prob:.1%}")
                        st.progress(prob)

            st.markdown(
                f'<div class="fact"><span><b>Did you know?</b> {guide["fact"]}</span></div>',
                unsafe_allow_html=True
            )

        except Exception as error:
            st.error(f"Could not process `{selected_file.name}`. Details: {error}")

# ---------------------------------------------------------
# 8. FOOTER
# ---------------------------------------------------------
st.markdown(
    '<div class="footer">EcoSort · MobileNetV2 · TrashNet dataset · Student project</div>',
    unsafe_allow_html=True
)
