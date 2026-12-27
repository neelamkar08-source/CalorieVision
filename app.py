"""
app.py
------
Main Streamlit web application for CalorieVision — an AI-based food
recognition and calorie estimation system designed as a Class 12 AI Capstone Project.
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from calorie_calculator import (
    calculate_nutrition,
    get_food_details,
    get_supported_foods,
    load_nutrition_db,
    search_foods,
)
from predict import (
    InvalidImageError,
    get_trained_classes,
    is_model_trained,
    predict_food,
)


BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.svg"

st.set_page_config(
    page_title="CalorieVision — AI Food & Nutrition",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_logo_data_uri() -> str:
    """Read assets/logo.svg as a base64 data URI for crisp HTML rendering."""
    if not LOGO_PATH.exists():
        return ""
    svg_bytes = LOGO_PATH.read_bytes()
    b64 = base64.b64encode(svg_bytes).decode("utf-8")
    return f"data:image/svg+xml;base64,{b64}"


def inject_custom_css() -> None:
    """Apply a soft pastel, food-inspired modern theme with editorial typography."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #22382E !important;
        }

        h1, h2, h3, .cv-display-font {
            font-family: 'Fraunces', Georgia, serif !important;
            letter-spacing: -0.02em;
            color: #1D352A !important;
        }

        /* Ensure all standard text, headings, labels, and captions are crisp and readable */
        .stApp, .stApp p, .stApp li, .stApp span, .stApp label,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stWidgetLabel"] p {
            color: #22382E;
        }

        [data-testid="stCaptionContainer"], .stCaption {
            color: #556B5E !important;
            opacity: 1 !important;
        }

        /* Soft pastel cream canvas */
        .stApp {
            background: linear-gradient(180deg, #FDFBF7 0%, #F7FAF5 100%);
        }

        /* Pastel sage sidebar */
        section[data-testid="stSidebar"] {
            background-color: #F3F6F0;
            border-right: 1px solid #E2E9DF;
        }

        /* Soft rounded cards */
        .cv-card {
            background: #FFFFFF;
            border: 1px solid #E6ECE3;
            border-radius: 22px;
            padding: 1.55rem;
            box-shadow: 0 8px 24px rgba(56, 86, 70, 0.05);
            margin-bottom: 1rem;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .cv-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(56, 86, 70, 0.08);
        }

        /* Pastel mint-to-peach hero banner */
        .cv-hero {
            background: linear-gradient(135deg, #D9EFE2 0%, #EBF6EE 52%, #FCEBE1 100%);
            border: 1px solid #D3E6D9;
            border-radius: 26px;
            padding: 2.6rem 2.4rem;
            box-shadow: 0 12px 30px rgba(90, 130, 108, 0.10);
            margin-bottom: 1.6rem;
        }

        .cv-hero h1 {
            font-family: 'Fraunces', Georgia, serif !important;
            color: #1A3328 !important;
            font-size: 2.55rem;
            font-weight: 800;
            margin-bottom: 0.6rem;
            line-height: 1.15;
        }

        .cv-hero p {
            color: #355245 !important;
            font-size: 1.06rem;
            line-height: 1.65;
            max-width: 700px;
            margin-bottom: 0;
        }

        .cv-badge {
            display: inline-block;
            background: #FFFFFF;
            color: #2D5A45 !important;
            border: 1px solid #CDE2D4;
            padding: 0.32rem 0.9rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.95rem;
            letter-spacing: 0.03em;
        }

        .cv-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 12px;
            font-weight: 800;
            font-size: 1rem;
            margin-bottom: 0.8rem;
        }

        .cv-step-mint { background: #DCF2E4; color: #1F4E3A; }
        .cv-step-peach { background: #FDE5D7; color: #7C4425; }
        .cv-step-butter { background: #FDF1CB; color: #6B5218; }

        .cv-metric-card {
            background: #FFFFFF;
            border: 1px solid #E6ECE3;
            border-radius: 18px;
            padding: 1.2rem 1.25rem;
            text-align: center;
            box-shadow: 0 4px 14px rgba(56, 86, 70, 0.04);
        }

        .cv-metric-label {
            font-size: 0.76rem;
            font-weight: 700;
            color: #6B7F73 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }

        .cv-metric-value {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.7rem;
            font-weight: 700;
            color: #2B5943;
        }

        .cv-calorie-highlight {
            background: linear-gradient(135deg, #6EA88E 0%, #86BFA5 100%);
            border-radius: 18px;
            padding: 1.25rem;
            text-align: center;
            box-shadow: 0 8px 20px rgba(110, 168, 142, 0.22);
        }

        .cv-calorie-highlight .cv-metric-label {
            color: #EFF9F3 !important;
        }

        .cv-calorie-highlight .cv-metric-value {
            color: #FFFFFF !important;
            font-size: 2rem;
        }

        .cv-pill {
            display: inline-block;
            background: #E8F5ED;
            color: #2B5943 !important;
            border: 1px solid #CBE5D5;
            border-radius: 999px;
            padding: 0.24rem 0.75rem;
            font-size: 0.76rem;
            font-weight: 600;
        }

        .cv-disclaimer {
            background: #FDF4E7;
            border-left: 4px solid #E3B587;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            font-size: 0.9rem;
            color: #5C4938 !important;
            margin-top: 1rem;
        }

        /* Pastel primary button */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #6EA88E 0%, #589479 100%);
            color: #FFFFFF !important;
            border: none;
            border-radius: 14px;
            padding: 0.7rem 1.5rem;
            font-weight: 700;
            box-shadow: 0 6px 16px rgba(110, 168, 142, 0.24);
            transition: all 0.2s ease;
        }

        div.stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #589479 0%, #487D65 100%);
            transform: translateY(-1px);
        }

        div.stButton > button {
            border-radius: 14px;
            font-weight: 600;
        }

        /* Soft progress bar tint */
        div.stProgress > div > div > div > div {
            background: linear-gradient(90deg, #86BFA5 0%, #589479 100%);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def set_page(page_name: str) -> None:
    """Update active page in Streamlit session state."""
    st.session_state["active_page"] = page_name


def render_sidebar() -> str:
    """Render sidebar branding, navigation menu, and model status indicator."""
    pages = [
        "Home",
        "Food Recognition",
        "Food Nutrition Library",
        "About the Project",
    ]
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home"

    logo_uri = _load_logo_data_uri()
    with st.sidebar:
        if logo_uri:
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:12px; margin-bottom:1.25rem;">
                    <img src="{logo_uri}" width="48" height="48" style="border-radius:14px;" />
                    <div>
                        <div class="cv-display-font" style="font-size:1.35rem; font-weight:800; color:#1D352A; line-height:1.1;">CalorieVision</div>
                        <div style="font-size:0.78rem; color:#556B5E; font-weight:500;">Pastel AI Nutrition Studio</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.title("🥗 CalorieVision")

        st.markdown("### Navigation")
        selected = st.radio(
            "Go to",
            pages,
            index=pages.index(st.session_state["active_page"]),
            label_visibility="collapsed",
        )
        if selected != st.session_state["active_page"]:
            st.session_state["active_page"] = selected
            st.rerun()

        st.divider()
        trained = is_model_trained()
        if trained:
            st.success("AI Vision Engine: Ready", icon="🌿")
        else:
            st.warning("AI Vision Engine: Preview Mode", icon="⚠️")
            st.caption(
                "Train `model/calorie_vision_model.keras` via `train_model.py` for full neural-network inference."
            )

        st.divider()
        st.caption("Class 12 AI Capstone Project • Python, TensorFlow & Streamlit")

    return st.session_state["active_page"]


def render_home_page() -> None:
    """Render the landing Home page."""
    st.markdown(
        """
        <div class="cv-hero">
            <div class="cv-badge">AI-Powered Food & Nutrition Studio</div>
            <h1>Know what's on your plate in seconds.</h1>
            <p>
                CalorieVision blends deep learning computer vision with a curated
                food nutrition library to recognise Indian & global dishes, desserts,
                and beverages from photos—estimating calories, protein, carbs, and fats
                for your chosen serving size.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    foods = get_supported_foods()
    trained_classes = get_trained_classes()
    ai_count = len(trained_classes) if trained_classes else len(foods)

    col_cta, col_info = st.columns([1.2, 2.8])
    with col_cta:
        if st.button("Start Food Recognition →", type="primary", use_container_width=True):
            set_page("Food Recognition")
            st.rerun()
    with col_info:
        st.info(
            f"Recognises {ai_count} dishes & desserts via AI (including Biryani, Idli, Dosa, Samosa, Dal, Paneer, Chicken Curry, Pizza, Burger, Cheesecake, Donut, Ice Cream & more) with {len(foods)} items in the Nutrition Library."
        )

    st.markdown("### How CalorieVision Works")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="cv-card">
                <div class="cv-step-num cv-step-mint">1</div>
                <h4 style="margin-top:0;">Upload a Food Photo</h4>
                <p style="color:#4A5E53; font-size:0.93rem; margin-bottom:0;">
                    Upload a clear JPG, JPEG, or PNG photo of your dish, snack, or dessert.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="cv-card">
                <div class="cv-step-num cv-step-peach">2</div>
                <h4 style="margin-top:0;">AI Recognition & Confirmation</h4>
                <p style="color:#4A5E53; font-size:0.93rem; margin-bottom:0;">
                    Our vision model predicts the food and confidence score. You can confirm or adjust it anytime.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="cv-card">
                <div class="cv-step-num cv-step-butter">3</div>
                <h4 style="margin-top:0;">Serving Size & Nutrition</h4>
                <p style="color:#4A5E53; font-size:0.93rem; margin-bottom:0;">
                    Pick Small, Medium, Large, or exact grams to estimate calories and macronutrients.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### System Highlights")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            f'<div class="cv-metric-card"><div class="cv-metric-label">Library Dishes</div><div class="cv-metric-value">{len(foods)}</div></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="cv-metric-card"><div class="cv-metric-label">AI Classes</div><div class="cv-metric-value">{ai_count}</div></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            '<div class="cv-metric-card"><div class="cv-metric-label">Vision Engine</div><div class="cv-metric-value">Deep CNN</div></div>',
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            '<div class="cv-metric-card"><div class="cv-metric-label">Nutrition Store</div><div class="cv-metric-value">Local CSV</div></div>',
            unsafe_allow_html=True,
        )


def render_recognition_page() -> None:
    """Render the interactive Food Recognition & Calorie Estimation workflow."""
    st.markdown("## Food Recognition & Calorie Estimator")
    st.caption(
        "Upload a food image to identify the dish, confirm or adjust the prediction, and estimate nutrition."
    )

    uploaded_file = st.file_uploader(
        "Upload a food image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="For best results, upload a well-lit, centred photo of a single dish.",
    )
    trained_classes = get_trained_classes()
    if trained_classes:
        st.caption(
            f"**AI Model trained on ({len(trained_classes)} classes):** "
            + ", ".join(trained_classes)
            + ". *(Other dishes like Aloo Paratha and Roti can be selected manually after upload.)*"
        )

    if uploaded_file is None:
        st.markdown(
            """
            <div class="cv-card" style="text-align:center; padding:2.4rem;">
                <h4 style="margin-bottom:0.4rem;">No image uploaded yet</h4>
                <p style="color:#556B5E; margin-bottom:0;">
                    Drag and drop a JPG, JPEG, or PNG photo above to begin AI analysis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        result = predict_food(uploaded_file)
    except InvalidImageError as exc:
        st.error(f"Invalid image: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error while processing image: {exc}")
        return

    if not result["is_trained_model"]:
        st.warning(
            "**Development Preview Mode:** No trained `.keras` model was found at "
            "`model/calorie_vision_model.keras`. Predictions shown here use deterministic "
            "color-profile matching so you can test the application workflow. "
            "Follow the `README.md` instructions to train the neural-network model on a food dataset."
        )
    elif not result["is_confident"]:
        st.warning(
            f"Low confidence ({result['confidence']*100:.1f}%). The image may be unclear or "
            "outside the supported categories. Please verify or select the correct food below."
        )

    left_col, right_col = st.columns([1.05, 1.35], gap="large")

    with left_col:
        st.markdown('<div class="cv-card">', unsafe_allow_html=True)
        st.image(result["image"], caption="Uploaded Food Image", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("#### Top Predictions")
        for pred in result["top_predictions"]:
            pct = pred["confidence"] * 100
            st.markdown(f"**{pred['label']}** — {pct:.1f}%")
            st.progress(min(max(pred["confidence"], 0.0), 1.0))

    with right_col:
        predicted_food = result["predicted_food"]
        confidence_pct = result["confidence"] * 100

        st.markdown(
            f"""
            <div class="cv-card">
                <span class="cv-pill">Step 1 • AI Prediction</span>
                <h3 style="margin:0.65rem 0 0.2rem 0;">{predicted_food}</h3>
                <p style="color:#4A5E53; margin-bottom:0;">
                    Confidence: <strong>{confidence_pct:.1f}%</strong>
                    {" (Trained AI Model)" if result["is_trained_model"] else " (Preview Heuristic)"}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Step 2: Confirm or Correct
        st.markdown("#### Step 2 • Confirm or Correct Food")
        supported_foods = get_supported_foods()
        default_idx = (
            supported_foods.index(predicted_food)
            if predicted_food in supported_foods
            else 0
        )

        confirmation_mode = st.radio(
            "Is the predicted food correct?",
            ["Yes, confirm prediction", "No, let me select the correct food"],
            horizontal=True,
        )
        if confirmation_mode == "Yes, confirm prediction" and predicted_food in supported_foods:
            confirmed_food = predicted_food
        else:
            confirmed_food = st.selectbox(
                "Select the actual food item:",
                supported_foods,
                index=default_idx,
            )

        # Step 3: Serving Size Selection
        st.markdown("#### Step 3 • Select Serving Quantity")
        food_meta = get_food_details(confirmed_food)
        serving_mode = st.radio(
            "How would you like to specify the portion?",
            ["Preset Serving (Small / Medium / Large)", "Custom Weight (grams)"],
            horizontal=True,
        )

        custom_grams = None
        serving_size = "Medium"
        if serving_mode == "Preset Serving (Small / Medium / Large)":
            size_labels = {
                "Small": f"Small (~{food_meta['small_g']:.0f} g {food_meta['serving_unit']})",
                "Medium": f"Medium (~{food_meta['medium_g']:.0f} g {food_meta['serving_unit']})",
                "Large": f"Large (~{food_meta['large_g']:.0f} g {food_meta['serving_unit']})",
            }
            serving_size = st.selectbox(
                "Choose serving size:",
                ["Small", "Medium", "Large"],
                index=1,
                format_func=lambda k: size_labels[k],
            )
        else:
            custom_grams = st.number_input(
                "Enter estimated weight in grams:",
                min_value=10,
                max_value=2000,
                value=int(food_meta["medium_g"]),
                step=10,
            )

        nutrition = calculate_nutrition(
            confirmed_food,
            serving_size=serving_size,
            custom_grams=custom_grams,
        )

        # Step 4: Display Nutritional Results
        st.markdown("#### Estimated Nutritional Breakdown")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f"""
                <div class="cv-calorie-highlight">
                    <div class="cv-metric-label">Calories</div>
                    <div class="cv-metric-value">{nutrition['calories_kcal']:.0f} kcal</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="cv-metric-card" style="background:#F3FAF5;">
                    <div class="cv-metric-label">Protein</div>
                    <div class="cv-metric-value">{nutrition['protein_g']:.1f} g</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""
                <div class="cv-metric-card" style="background:#FFF6EE;">
                    <div class="cv-metric-label">Carbs</div>
                    <div class="cv-metric-value" style="color:#7C4425;">{nutrition['carbs_g']:.1f} g</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                f"""
                <div class="cv-metric-card" style="background:#FFF9EB;">
                    <div class="cv-metric-label">Fats</div>
                    <div class="cv-metric-value" style="color:#6B5218;">{nutrition['fats_g']:.1f} g</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="cv-card" style="margin-top:0.9rem;">
                <strong>Dish:</strong> {nutrition['food_name']} ({nutrition['category']})<br/>
                <strong>Serving:</strong> {nutrition['serving_label']}<br/>
                <strong>Dietary Fiber:</strong> {nutrition['fiber_g']:.1f} g<br/>
                <strong>Reference (per 100 g):</strong> {nutrition['per_100g']['calories_kcal']:.0f} kcal •
                {nutrition['per_100g']['protein_g']:.1f} g protein •
                {nutrition['per_100g']['carbs_g']:.1f} g carbs •
                {nutrition['per_100g']['fats_g']:.1f} g fats
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="cv-disclaimer">
                <strong>Note:</strong> Calorie and macronutrient figures are approximate estimates
                computed from our nutritional database. Actual values vary with ingredients, oil/ghee
                used, and cooking methods.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_library_page() -> None:
    """Render the searchable Food Nutrition Library page."""
    st.markdown("## Food Nutrition Library")
    st.caption(
        "Browse all supported dishes and desserts and inspect their approximate nutritional values per 100 g."
    )

    all_records = load_nutrition_db()
    categories = ["All"] + sorted({item["category"] for item in all_records})

    col_search, col_cat = st.columns([2, 1])
    with col_search:
        query = st.text_input(
            "Search foods",
            placeholder="Search by dish or dessert (e.g., Dal, Dosa, Cheesecake, Pizza)...",
        )
    with col_cat:
        selected_cat = st.selectbox("Filter by category", categories)

    filtered = search_foods(query)
    if selected_cat != "All":
        filtered = [item for item in filtered if item["category"] == selected_cat]

    if not filtered:
        st.info("No matching food items found. Try clearing your search filter.")
        return

    st.write(f"Showing **{len(filtered)}** food item(s)")
    cols = st.columns(2, gap="medium")
    for idx, item in enumerate(filtered):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="cv-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <h4 style="margin:0;">{item['food_name']}</h4>
                        <span class="cv-pill">{item['category']}</span>
                    </div>
                    <p style="color:#556B5E; font-size:0.88rem; margin:0.45rem 0 0.9rem 0;">
                        {item['description']}
                    </p>
                    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:8px; text-align:center; background:#F6FAF5; padding:0.75rem; border-radius:14px; border:1px solid #E6EFE4;">
                        <div><div style="font-size:0.72rem; color:#6B7F73;">CALORIES</div><strong>{item['calories_per_100g']:.0f} kcal</strong></div>
                        <div><div style="font-size:0.72rem; color:#6B7F73;">PROTEIN</div><strong>{item['protein_per_100g']:.1f} g</strong></div>
                        <div><div style="font-size:0.72rem; color:#6B7F73;">CARBS</div><strong>{item['carbs_per_100g']:.1f} g</strong></div>
                        <div><div style="font-size:0.72rem; color:#6B7F73;">FATS</div><strong>{item['fats_per_100g']:.1f} g</strong></div>
                    </div>
                    <div style="font-size:0.8rem; color:#556B5E; margin-top:0.7rem;">
                        Typical servings ({item['serving_unit']}): Small {item['small_g']:.0f}g • Medium {item['medium_g']:.0f}g • Large {item['large_g']:.0f}g
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_about_page() -> None:
    """Render the About the Project page with capstone documentation."""
    st.markdown("## About CalorieVision")

    st.markdown(
        """
        <div class="cv-card">
            <h4>Problem Statement</h4>
            <p>
                Tracking daily calorie and macronutrient intake is challenging, especially for
                home-cooked Indian meals and mixed diets where portion sizes and recipes vary widely.
                Manually searching nutrition tables for every dish is tedious and discourages consistent
                healthy habits.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown(
            """
            <div class="cv-card">
                <h4>Project Objectives</h4>
                <ul>
                    <li>Recognise Indian dishes, desserts, and popular meals from uploaded images using deep learning.</li>
                    <li>Provide an intuitive, calming, user-friendly web interface built with Python and Streamlit.</li>
                    <li>Allow users to confirm or correct AI predictions before calculating nutrition.</li>
                    <li>Estimate calories, protein, carbs, and fats using a structured CSV database and serving sizes.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="cv-card">
                <h4>How the AI Model Works</h4>
                <p>
                    CalorieVision uses a <strong>Convolutional Neural Network (CNN)</strong> with
                    <strong>transfer learning</strong> in TensorFlow/Keras:
                </p>
                <ol>
                    <li>Images are resized to <code>224×224</code> and normalized.</li>
                    <li>Pretrained convolutional layers extract visual features (textures, shapes, colors).</li>
                    <li>A custom classification head (<code>GlobalAveragePooling2D</code> + <code>Dropout</code> + <code>Dense Softmax</code>) predicts the food category.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="cv-card">
            <h4>Technologies Used</h4>
            <p>
                <strong>Python</strong> • <strong>Streamlit</strong> (Web UI) •
                <strong>TensorFlow / Keras</strong> (Deep Learning & Transfer Learning) •
                <strong>Pillow</strong> (Image Validation & Preprocessing) •
                <strong>Pandas & NumPy</strong> (Data & Numerical Processing) •
                <strong>Scikit-Learn</strong> (Accuracy, Precision, Recall & Confusion Matrix) •
                <strong>CSV</strong> (Lightweight Nutrition Database)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="cv-card">
            <h4>Limitations & Responsible AI</h4>
            <ul>
                <li><strong>Approximate Values:</strong> Photographs cannot directly measure hidden ingredients such as oil, butter, ghee, or sugar.</li>
                <li><strong>Single-Dish Focus:</strong> The classifier works best when one primary dish is centred in the frame rather than a full multi-item thali.</li>
                <li><strong>Category Scope:</strong> Only the food classes included during training can be recognised automatically.</li>
                <li><strong>Educational Purpose:</strong> Intended as a Class 12 AI Capstone demonstration, not a medical or clinical nutrition tool.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    active_page = render_sidebar()

    if active_page == "Home":
        render_home_page()
    elif active_page == "Food Recognition":
        render_recognition_page()
    elif active_page == "Food Nutrition Library":
        render_library_page()
    elif active_page == "About the Project":
        render_about_page()


if __name__ == "__main__":
    main()
