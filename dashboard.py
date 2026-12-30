import base64, html, io, os
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import doctors
import translate
from PIL import Image

PAGES = {  # page: (icon, English, Tamil)
    "Dashboard": ("🏠", "Dashboard", "முகப்பு"),
    "AI Disease Prediction": ("💜", "Healthcare", "மருத்துவம்"),
    "AI Skin Disease Detection": ("🩵", "Skin Detection", "தோல் பரிசோதனை"),
    "Smart Crop Disease Detection": ("🌿", "Crop Disease", "பயிர் நோய்"),
    "AI Smart Irrigation": ("💧", "Smart Irrigation", "நீர்ப்பாசனம்"),
    "AI Crop Yield Prediction": ("🌾", "Crop Yield", "மகசூல்"),
    "History & Reports": ("📋", "History", "வரலாறு"),
    "Reports": ("📊", "Reports", "அறிக்கைகள்"),
    "Settings": ("⚙️", "Settings", "அமைப்புகள்"),
    "About": ("ℹ️", "About", "பற்றி"),
}

CSS = """<style>
.stApp{background:#061129;color:#eef2ff}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:100%;width:100%;padding:2.5rem 1.5rem 1rem}
section[data-testid="stSidebar"]{background:linear-gradient(#08142f,#061129);border-right:1px solid #1c3160}
section[data-testid="stSidebar"] *{color:#e5edff}
.st-key-page label{width:100%;padding:9px 12px;border-radius:10px}
.st-key-page label>div:first-child{display:none}
.st-key-page label:has(input:checked){background:linear-gradient(90deg,#0a5cff,#0a3aa8)}
.panel,.bar{background:#0a1a3d;border:1px solid #1d3a75;border-radius:12px;padding:14px;margin-bottom:12px}
.bar,.row{display:flex;gap:12px;align-items:center;justify-content:space-between}
.hero{border:1px solid #22d3ee;border-radius:14px;padding:70px 40px;margin-bottom:14px;background-size:cover;background-position:center}
.hero h1{margin:0;color:#fff;font-size:44px}.hero b{color:#22d3ee}
.card{height:220px;border-radius:12px;border:1px solid;display:flex;flex-direction:column;justify-content:flex-end;text-align:center;padding:10px;background-size:cover;background-position:center}
.card b{font-size:16px}.card small{color:#dbe4ff}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.stat{border-radius:9px;padding:8px 10px;font-size:11px}.stat b{display:block;font-size:20px}
.thumb{flex:none;width:52px;height:52px;border-radius:9px;background-size:cover;background-position:center}
.big{width:96px;height:120px}
.item{display:flex;gap:10px;align-items:center;margin-top:10px;border-left:2px solid #2f5bb7;padding-left:9px;position:relative}
.dot{position:absolute;left:-6px;width:10px;height:10px;border-radius:50%}
[data-testid="stMetric"]{background:linear-gradient(120deg,#18234a,#0b2850);border:1px solid #7652c5;border-radius:16px;padding:18px}
[data-testid="stMetricValue"]{white-space:normal}
@media(max-width:700px){.block-container{padding:1rem .65rem;max-width:100%}section[data-testid="stSidebar"]{min-width:0} .bar{flex-wrap:wrap} .hero{padding:32px 16px} .hero h1{font-size:30px}}
.badge{background:#4ade80;color:#04210f;border-radius:12px;padding:1px 9px;font-weight:700}
</style>"""

CARDS = [  # page, title, Tamil, subtitle, image, colour
    ("AI Disease Prediction", "AI Disease Prediction System", "AI நோய் கணிப்பு", "Diabetes, Heart, Kidney, Liver & More", "disease", "#ff2d55"),
    ("AI Skin Disease Detection", "AI Skin Disease Detection", "AI தோல் நோய் கண்டறிதல்", "7 types of skin lesions", "skin", "#8b3dff"),
    ("Smart Crop Disease Detection", "Smart Crop Disease Detection", "பயிர் நோய் கண்டறிதல்", "Identify Plant Diseases", "crop", "#22c02a"),
    ("AI Smart Irrigation", "AI Smart Irrigation System", "ஸ்மார்ட் நீர்ப்பாசனம்", "Predict Water Needs", "irrigation", "#ff8a00"),
    ("AI Crop Yield Prediction", "AI Crop Yield Prediction", "பயிர் மகசூல் கணிப்பு", "Estimate Crop Production", "yield", "#0a84ff"),
]

@st.cache_data
def bg(name):
    for path in (f"assets/{name}_bg.png", f"assets/assets{name}_bg.png.png"):
        if os.path.exists(path):
            img = Image.open(path).convert("RGB")
            img.thumbnail((1400, 1400))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=80)
            return "url(data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode() + ")"
    return "none"

THUMBS = {  # module: (title, image, dot colour)
    "AI Skin Detection": ("Skin Disease Analysis", "skin", "#f472b6"),
    "Crop Disease Detection": ("Plant Disease Detection", "crop", "#22c55e"),
    "Crop Yield Prediction": ("Crop Yield Prediction", "yield", "#facc15"),
    "Smart Irrigation": ("Smart Irrigation", "irrigation", "#38bdf8"),
    "AI Disease Prediction": ("Health Prediction", "disease", "#818cf8"),
}

def skin_photo():
    img = st.session_state.get("skin_img")  # visible only to this visitor
    if img is None:
        return bg("skin")
    img = img.copy()
    img.thumbnail((300, 300))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return "url(data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode() + ")"

def when(t):
    return datetime.strptime(str(t), "%Y-%m-%d %H:%M:%S").astimezone(ZoneInfo("Asia/Kolkata")).strftime("%b %d, %Y – %I:%M %p")

def go_to(page):
    st.session_state.page = page

MENU_ICONS = {  # page: file name in assets/icons
    "Dashboard": "home", "AI Disease Prediction": "disease", "AI Skin Disease Detection": "skin",
    "Smart Crop Disease Detection": "crop", "AI Smart Irrigation": "irrigation",
    "AI Crop Yield Prediction": "yield", "History & Reports": "history", "Reports": "reports",
    "Settings": "settings", "About": "about",
}

def menu_label(page, text):
    path = f"assets/icons/{MENU_ICONS.get(page)}.png"
    if not os.path.exists(path):
        return text
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"![icon](data:image/png;base64,{data}) {text}"

ICON_CSS = "<style>.st-key-page p img{height:28px!important;max-height:28px!important;width:28px;object-fit:contain;margin-right:10px;vertical-align:middle}</style>"

# menu (10 pages, in order), then 5 card titles, then the button
WORDS = {
    "हिन्दी": "डैशबोर्ड|स्वास्थ्य सेवा|त्वचा जाँच|फसल रोग|स्मार्ट सिंचाई|फसल उपज|इतिहास|रिपोर्ट|सेटिंग्स|परिचय|AI रोग पूर्वानुमान|AI त्वचा रोग पहचान|फसल रोग पहचान|AI स्मार्ट सिंचाई|AI फसल उपज पूर्वानुमान|विश्लेषण शुरू करें",
    "తెలుగు": "డాష్‌బోర్డ్|ఆరోగ్య సంరక్షణ|చర్మ పరీక్ష|పంట వ్యాధి|స్మార్ట్ నీటిపారుదల|పంట దిగుబడి|చరిత్ర|నివేదికలు|సెట్టింగ్‌లు|గురించి|AI వ్యాధి అంచనా|AI చర్మ వ్యాధి గుర్తింపు|పంట వ్యాధి గుర్తింపు|AI స్మార్ట్ నీటిపారుదల|AI పంట దిగుబడి అంచనా|విశ్లేషణ ప్రారంభించండి",
    "ಕನ್ನಡ": "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್|ಆರೋಗ್ಯ ಸೇವೆ|ಚರ್ಮ ಪರೀಕ್ಷೆ|ಬೆಳೆ ರೋಗ|ಸ್ಮಾರ್ಟ್ ನೀರಾವರಿ|ಬೆಳೆ ಇಳುವರಿ|ಇತಿಹಾಸ|ವರದಿಗಳು|ಸೆಟ್ಟಿಂಗ್‌ಗಳು|ಕುರಿತು|AI ರೋಗ ಮುನ್ಸೂಚನೆ|AI ಚರ್ಮ ರೋಗ ಪತ್ತೆ|ಬೆಳೆ ರೋಗ ಪತ್ತೆ|AI ಸ್ಮಾರ್ಟ್ ನೀರಾವರಿ|AI ಬೆಳೆ ಇಳುವರಿ ಮುನ್ಸೂಚನೆ|ವಿಶ್ಲೇಷಣೆ ಆರಂಭಿಸಿ",
    "മലയാളം": "ഡാഷ്‌ബോർഡ്|ആരോഗ്യ സേവനം|ചർമ്മ പരിശോധന|വിള രോഗം|സ്മാർട്ട് ജലസേചനം|വിളവ്|ചരിത്രം|റിപ്പോർട്ടുകൾ|ക്രമീകരണങ്ങൾ|വിവരം|AI രോഗ പ്രവചനം|AI ചർമ്മരോഗ നിർണ്ണയം|വിള രോഗ നിർണ്ണയം|AI സ്മാർട്ട് ജലസേചനം|AI വിളവ് പ്രവചനം|വിശകലനം ആരംഭിക്കുക",
}
LANGUAGES = ["English", "தமிழ்", *WORDS]

def word(index, english):
    words = WORDS.get(st.session_state.get("lang"))
    return words.split("|")[index] if words else english

def page_name(page):
    if st.session_state.get("lang") == "தமிழ்":
        return PAGES[page][2]
    return word(list(PAGES).index(page), PAGES[page][1])

def use_tamil():
    st.session_state.lang = "தமிழ்"

LANG_CSS = """<style>
.st-key-langbar [data-testid="stHorizontalBlock"]{flex-wrap:nowrap}
.st-key-langbar [data-testid="stColumn"]{min-width:0}
.st-key-langbar div[data-baseweb="select"]>div,.st-key-langbar button{background:#0a1a3d!important;color:#fff!important;border:1px solid #2b4274!important;border-radius:999px!important;min-height:42px}
.st-key-langbar button{border-color:#2f5bff!important;width:100%}
</style>"""

def sidebar():
    st.markdown(CSS + ICON_CSS + LANG_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.image("assets/logo.png", use_container_width=True)
        ta = st.session_state.get("lang") == "தமிழ்"
        page = st.radio("Navigation", list(PAGES), key="page", label_visibility="collapsed",
                        format_func=lambda p: menu_label(p, page_name(p)))
        doctors.sidebar_map()
        with st.container(key="langbar"):
            st.selectbox("🌐 Language", LANGUAGES, key="lang", format_func=lambda x: "🌐 " + x)
            st.button("தமிழ்", on_click=use_tamil, use_container_width=True)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    st.markdown(f"<div class='bar'><div><small>Explore AI-powered solutions for better health and smart farming.</small></div><div>📅 {now:%b %d, %Y} &nbsp; 🕓 {now:%I:%M %p} &nbsp; 🔔 &nbsp; 👤</div></div>", unsafe_allow_html=True)
    if page == "Reports":
        reports()
    return page, lang

def dashboard(df, ta, skin_info):
    st.markdown(f"<div class='hero' style='background-image:linear-gradient(90deg,#061a3df2 35%,#061a3d22),{bg('banner' if os.path.exists('assets/banner_bg.png') else 'yield')}'><h1><b>AI</b> SmartCare</h1><h4>Integrated AI Healthcare & Smart Agriculture Platform</h4><i style='color:#4ade80'>Predict • Understand • Get Solutions</i></div>", unsafe_allow_html=True)

    for i, (col, (page, title, tamil, sub, img, c)) in enumerate(zip(st.columns(5), CARDS)):
        with col, st.container(key=f"card{i}"):
            st.markdown(f"<style>.st-key-card{i} button{{background:{c};border:0;border-radius:20px;color:#fff}}</style><div class='card' style='border-color:{c};background-image:linear-gradient(to top,{c}ee,{c}22),{bg(img)}'><b>{tamil if st.session_state.get("lang") == "தமிழ்" else word(10 + i, title)}</b><small>{sub}</small></div>", unsafe_allow_html=True)
            st.button(word(15, "Start Analysis") + " →", key=f"go{i}", on_click=go_to, args=(page,), use_container_width=True)

    st.markdown("""<style>
.st-key-pa,.st-key-pb,.st-key-pc{background:linear-gradient(160deg,#0d2152,#08163a);border:1px solid #2451a6;border-radius:14px;padding:14px;height:100%;box-shadow:0 0 14px #0a5cff33}
.st-key-pb button,.st-key-pc button{background:#0b2a6b;color:#4cc3ff;border:1px solid #2563eb;border-radius:999px;min-height:32px}
.ttl{font-size:17px;font-weight:700}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin-top:8px}
.tile{display:flex;gap:8px;align-items:center;border-radius:10px;border:1px solid #ffffff22;padding:9px;font-size:11px}
.tile i{font-size:22px;font-style:normal}.tile b{display:block;font-size:19px}
.irr{background:linear-gradient(90deg,#0d4a2e,#0a2f28);border:1px solid #22c55e;border-radius:10px;padding:10px 14px;margin-top:10px}
.foot{display:flex;flex-wrap:wrap;gap:10px 28px;align-items:center;border-top:1px solid #2451a6;margin-top:16px;padding:14px 6px}
.foot em{margin-left:auto;font-family:'Dancing Script','Segoe Script',cursive;font-size:18px}
.foot{justify-content:space-between}
@media(min-width:601px){.st-key-bottom [data-testid="stHorizontalBlock"]{flex-wrap:nowrap}.st-key-bottom [data-testid="stColumn"]{min-width:0}.foot{flex-wrap:nowrap;white-space:nowrap}}
@media(min-width:601px) and (max-width:1100px){.st-key-bottom,.foot{width:1080px!important;max-width:none!important;zoom:.8}}
@media(min-width:601px) and (max-width:900px){.st-key-bottom,.foot{zoom:.68}}
@media(min-width:601px) and (max-width:760px){.st-key-bottom,.foot{zoom:.61}}
@media(max-width:600px){.st-key-bottom [data-testid="stHorizontalBlock"]{flex-wrap:wrap}.st-key-bottom [data-testid="stColumn"]{min-width:100%}.foot{justify-content:center}.foot em{margin:0;text-align:center}}
@media(max-width:600px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>""", unsafe_allow_html=True)
    with st.container(key="bottom"):
        left, mid, right = st.columns([1.55, 1.3, 1])
    with left, st.container(key="pa"):
        st.markdown("<div class='ttl'>📊 Overall Analytics</div>", unsafe_allow_html=True)
        n = len(df)
        conf = f"{df['Confidence'].mean():.1f}%" if n else "—"
        tiles = [("💙", "Total Predictions", n, "#12306b"), ("✅", "Avg Confidence", conf, "#0f4a34"),
                 ("🩺", "Healthcare", int((df.Category == "Healthcare").sum()), "#35226b"),
                 ("🍃", "Agriculture", int((df.Category == "Agriculture").sum()), "#5a3a12")]
        st.markdown("<div class='tiles'>" + "".join(f"<div class='tile' style='background:{c}'><i>{i}</i><div>{l}<b>{v}</b></div></div>" for i, l, v, c in tiles) + "</div>", unsafe_allow_html=True)
        days = pd.date_range(end=pd.Timestamp.now().normalize(), periods=30)
        dates = pd.to_datetime(df.Date, errors="coerce").dt.normalize()
        fig = go.Figure()
        for cat, c in (("Healthcare", "#0a84ff"), ("Agriculture", "#22e58a")):
            counts = dates[df.Category == cat].value_counts().reindex(days, fill_value=0)
            fig.add_scatter(x=days, y=counts.values, name=cat, mode="lines+markers", line=dict(color=c, width=3, shape="spline", smoothing=0.6))
        fig.update_layout(template="plotly_dark", height=190, margin=dict(l=0, r=0, t=28, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.25, x=0.3))
        fig.update_xaxes(tickformat="%b %d", dtick=7 * 86400000, tick0=days[1], fixedrange=True)
        fig.update_yaxes(rangemode="tozero", tickformat="d", fixedrange=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with mid, st.container(key="pb"):
        skin = df[df.Module == "AI Skin Detection"].head(1)
        body = "<p>Run a skin analysis to see insights here.</p>"
        if len(skin):
            r = skin.iloc[0]
            info = next((v for v in skin_info.values() if v.get("name") == r.Prediction), {})
            details = "".join(f"<div>• <b>{k.title()}:</b> {', '.join(info[k]) if isinstance(info[k], list) else info[k]}</div>" for k in ("causes", "solution", "precaution") if k in info)
            body = f"<div style='display:flex;gap:12px;margin-top:10px;font-size:13px'><div class='thumb big' style='background-image:{skin_photo()}'></div><div style='flex:1;min-width:0'>Possible Skin Disease: <b style='color:#f472b6'>{html.escape(str(r.Prediction))}</b> <span class='badge'>{r.Confidence}%</span>{details}</div></div>"
        st.markdown(f"<div class='ttl'>💡 Smart Insights</div>{body}", unsafe_allow_html=True)
        st.button("View Details →", on_click=go_to, args=("History & Reports",), key="details")
        water = df[df.Module == "Smart Irrigation"].head(1)
        tip = str(water.iloc[0].Prediction) if len(water) else "Run Smart Irrigation to get advice."
        st.markdown(f"<div class='irr'>🍃 <b>Irrigation Recommendation</b><br>💧 {html.escape(tip)}</div>", unsafe_allow_html=True)

    with right, st.container(key="pc"):
        rows = ""
        for r in df.head(4).itertuples():
            title, img, c = THUMBS.get(r.Module, (r.Module, "crop", "#38bdf8"))
            rows += f"<div class='item'><span class='dot' style='background:{c}'></span><div class='thumb' style='width:42px;height:42px;background-image:{bg(img)}'></div><div style='font-size:13px'><b>{html.escape(str(title))}</b><br><small>{when(r.Time)}</small></div></div>"
        rows = rows or "<p>No activity yet.</p>"
        st.markdown(f"<div class='ttl'>🕘 Recent Activity</div>{rows}", unsafe_allow_html=True)
        st.button("View All →", on_click=go_to, args=("History & Reports",), key="viewall")

    st.markdown("<div class='foot'><span>🛡️ Secure & Reliable</span><span>|</span><span>🚀 Powered by AI & ML</span><span>|</span><span>🌐 English / தமிழ்</span><em>Building a Smarter, Healthier and Greener World... 🍃</em></div>", unsafe_allow_html=True)
