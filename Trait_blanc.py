import streamlit as st
from PIL import Image
import numpy as np
import cv2
from io import BytesIO
import html


# ============================================================
# 1. Chargement image
# ============================================================

def load_image(uploaded_file):
    image = Image.open(uploaded_file)
    image = image.convert("RGB")
    return image


# ============================================================
# 2. Prétraitement
# ============================================================

def preprocess_to_gray(image):
    image_np = np.array(image)
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    return gray


def create_binary_mask(
    gray_image,
    threshold_value=180,
    blur_size=1,
    adaptive_threshold=False,
):
    """
    Crée un masque :
    - traits noirs d'origine = blanc
    - fond blanc d'origine = noir
    """

    if blur_size < 1:
        blur_size = 1

    if blur_size % 2 == 0:
        blur_size += 1

    if blur_size > 1:
        gray_blur = cv2.GaussianBlur(gray_image, (blur_size, blur_size), 0)
    else:
        gray_blur = gray_image.copy()

    if adaptive_threshold:
        mask = cv2.adaptiveThreshold(
            gray_blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            10
        )
    else:
        _, mask = cv2.threshold(
            gray_blur,
            threshold_value,
            255,
            cv2.THRESH_BINARY_INV
        )

    return mask


def clean_mask(
    mask,
    open_iterations=0,
    close_iterations=0,
    dilate_iterations=0,
    erode_iterations=0,
    min_area=0
):
    """
    Nettoyage du masque sans transformer les traits en blocs.
    """

    cleaned = mask.copy()
    kernel = np.ones((3, 3), np.uint8)

    if open_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_OPEN,
            kernel,
            iterations=open_iterations
        )

    if close_iterations > 0:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=close_iterations
        )

    if dilate_iterations > 0:
        cleaned = cv2.dilate(
            cleaned,
            kernel,
            iterations=dilate_iterations
        )

    if erode_iterations > 0:
        cleaned = cv2.erode(
            cleaned,
            kernel,
            iterations=erode_iterations
        )

    if min_area > 0:
        contours, _ = cv2.findContours(
            cleaned,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        filtered = np.zeros_like(cleaned)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= min_area:
                cv2.drawContours(
                    filtered,
                    [contour],
                    -1,
                    255,
                    thickness=cv2.FILLED
                )

        cleaned = filtered

    return cleaned


# ============================================================
# 3. PNG transparent depuis masque
# ============================================================

def mask_to_transparent_png(
    mask,
    output_width,
    softness=0
):
    """
    Convertit le masque des traits en PNG transparent :
    - traits blancs
    - fond transparent

    Cette méthode évite de remplir les grandes formes.
    """

    original_height, original_width = mask.shape[:2]

    scale = output_width / original_width
    output_height = int(original_height * scale)

    resized_mask = cv2.resize(
        mask,
        (output_width, output_height),
        interpolation=cv2.INTER_CUBIC
    )

    if softness > 0:
        blur_size = softness * 2 + 1
        resized_mask = cv2.GaussianBlur(
            resized_mask,
            (blur_size, blur_size),
            0
        )

    rgba = np.zeros(
        (output_height, output_width, 4),
        dtype=np.uint8
    )

    rgba[:, :, 0] = 255
    rgba[:, :, 1] = 255
    rgba[:, :, 2] = 255
    rgba[:, :, 3] = resized_mask

    result_image = Image.fromarray(rgba, mode="RGBA")

    buffer = BytesIO()
    result_image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer, result_image


# ============================================================
# 4. SVG vectoriel avec fill-rule evenodd
# ============================================================

def contour_to_svg_path(contour):
    points = contour.squeeze()

    if len(points.shape) != 2 or len(points) < 2:
        return ""

    path = f"M {points[0][0]} {points[0][1]} "

    for point in points[1:]:
        x, y = point
        path += f"L {x} {y} "

    path += "Z "
    return path


def mask_to_svg_evenodd(
    mask,
    simplify_epsilon=0.5,
    fill_color="#FFFFFF"
):
    """
    Vectorise le masque en SVG.

    Important :
    - RETR_TREE conserve les contours internes.
    - fill-rule='evenodd' évite de transformer les zones creuses en blocs pleins.
    """

    height, width = mask.shape[:2]

    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    path_data_all = ""

    for contour in contours:
        if len(contour) < 3:
            continue

        if simplify_epsilon > 0:
            contour = cv2.approxPolyDP(
                contour,
                simplify_epsilon,
                True
            )

        path_data = contour_to_svg_path(contour)

        if path_data:
            path_data_all += path_data + "\n"

    svg_content = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg
    xmlns="http://www.w3.org/2000/svg"
    width="{width}"
    height="{height}"
    viewBox="0 0 {width} {height}">
    <path
        d="{html.escape(path_data_all)}"
        fill="{fill_color}"
        stroke="none"
        fill-rule="evenodd"/>
</svg>
'''

    return svg_content, len(contours)


def svg_to_bytes(svg_content):
    buffer = BytesIO()
    buffer.write(svg_content.encode("utf-8"))
    buffer.seek(0)
    return buffer


# ============================================================
# 5. Interface Streamlit
# ============================================================

st.set_page_config(
    page_title="Plan noir vers traits blancs transparents",
    layout="wide"
)

st.title("Conversion plan noir/blanc vers PNG transparent")

st.write(
    "Cette version garde les traits et évite de remplir les grandes surfaces. "
    "Le résultat final est un PNG avec traits blancs et fond transparent."
)

uploaded_file = st.file_uploader(
    "Importer une image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    st.sidebar.header("Détection des traits")

    adaptive_threshold = st.sidebar.checkbox(
        "Seuillage adaptatif",
        value=False,
        help="À utiliser surtout si la photo a des ombres ou un fond irrégulier."
    )

    threshold_value = st.sidebar.slider(
        "Seuil de détection",
        min_value=0,
        max_value=255,
        value=200,
        step=1,
        disabled=adaptive_threshold
    )

    blur_size = st.sidebar.select_slider(
        "Flou avant détection",
        options=[1, 3, 5, 7],
        value=1,
        help="Pour un plan propre, laisse à 1. Trop de flou peut fusionner les traits."
    )

    st.sidebar.header("Nettoyage")

    open_iterations = st.sidebar.slider(
        "Supprimer petits bruits",
        min_value=0,
        max_value=3,
        value=0,
        step=1
    )

    close_iterations = st.sidebar.slider(
        "Boucher micro-coupures",
        min_value=0,
        max_value=3,
        value=0,
        step=1
    )

    dilate_iterations = st.sidebar.slider(
        "Épaissir les traits",
        min_value=0,
        max_value=3,
        value=0,
        step=1
    )

    erode_iterations = st.sidebar.slider(
        "Affiner les traits",
        min_value=0,
        max_value=3,
        value=0,
        step=1
    )

    min_area = st.sidebar.slider(
        "Supprimer petits parasites",
        min_value=0,
        max_value=300,
        value=0,
        step=1,
        help="À garder à 0 au début. Trop haut peut supprimer les petits détails."
    )

    st.sidebar.header("Export PNG")

    output_width = st.sidebar.slider(
        "Largeur finale du PNG",
        min_value=1000,
        max_value=12000,
        value=4000,
        step=100
    )

    softness = st.sidebar.slider(
        "Adoucissement des traits",
        min_value=0,
        max_value=3,
        value=0,
        step=1
    )

    st.sidebar.header("Export SVG")

    simplify_epsilon = st.sidebar.slider(
        "Simplification SVG",
        min_value=0.0,
        max_value=5.0,
        value=0.5,
        step=0.1,
        help="Plus c'est bas, plus le SVG garde les détails."
    )

    # ----------------------------
    # Traitement
    # ----------------------------

    original_image = load_image(uploaded_file)
    gray = preprocess_to_gray(original_image)

    raw_mask = create_binary_mask(
        gray_image=gray,
        threshold_value=threshold_value,
        blur_size=blur_size,
        adaptive_threshold=adaptive_threshold
    )

    cleaned_mask = clean_mask(
        raw_mask,
        open_iterations=open_iterations,
        close_iterations=close_iterations,
        dilate_iterations=dilate_iterations,
        erode_iterations=erode_iterations,
        min_area=min_area
    )

    png_buffer, result_image = mask_to_transparent_png(
        mask=cleaned_mask,
        output_width=output_width,
        softness=softness
    )

    svg_content, contour_count = mask_to_svg_evenodd(
        mask=cleaned_mask,
        simplify_epsilon=simplify_epsilon,
        fill_color="#FFFFFF"
    )

    # ----------------------------
    # Affichage
    # ----------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Image originale")
        st.image(original_image, use_container_width=True)
        st.write(
            f"Dimensions originales : "
            f"`{original_image.width} x {original_image.height}px`"
        )

    with col2:
        st.subheader("PNG final fond transparent")
        st.image(result_image, use_container_width=True)
        st.write(
            f"Dimensions finales : "
            f"`{result_image.width} x {result_image.height}px`"
        )

    st.subheader("Masque des traits détectés")
    st.image(cleaned_mask, use_container_width=True)

    st.write(f"Contours SVG détectés : `{contour_count}`")

    # ----------------------------
    # Téléchargements
    # ----------------------------

    st.download_button(
        label="Télécharger le PNG transparent",
        data=png_buffer,
        file_name="plan_traits_blancs_fond_transparent.png",
        mime="image/png"
    )

    st.download_button(
        label="Télécharger le SVG vectoriel",
        data=svg_to_bytes(svg_content),
        file_name="plan_vectorise_traits_blancs.svg",
        mime="image/svg+xml"
    )

else:
    st.info("Importe une image JPG ou PNG pour commencer.")