import base64, json, math, urllib.parse, urllib.request, html
import pandas as pd
import pydeck as pdk
from PIL import Image
import streamlit as st
from streamlit_js_eval import get_geolocation

AGENT = {"User-Agent": "AI-SmartCare-student-project/1.0"}

def fetch(url, data=None):
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=AGENT), timeout=30) as r:
        return json.load(r)

@st.cache_data(ttl=86400, show_spinner=False)
def locate(place):
    q = urllib.parse.urlencode({"q": place, "format": "json", "limit": 1})
    found = fetch("https://nominatim.openstreetmap.org/search?" + q)
    return (float(found[0]["lat"]), float(found[0]["lon"])) if found else None

@st.cache_data(ttl=3600, show_spinner="Finding doctors nearby...")
def nearby(lat, lon):
    query = f'[out:json][timeout:25];nwr["amenity"~"^(doctors|clinic|hospital)$"](around:15000,{lat},{lon});out center 200;'
    result = fetch("https://overpass-api.de/api/interpreter", urllib.parse.urlencode({"data": query}).encode())
    places = []
    for e in result["elements"]:
        tags, pos = e.get("tags", {}), e.get("center", e)
        if "name" not in tags:
            continue
        km = 111 * math.hypot(pos["lat"] - lat, (pos["lon"] - lon) * math.cos(math.radians(lat)))
        places.append({"name": tags["name"], "lat": pos["lat"], "lon": pos["lon"], "km": km,
                       "type": tags["amenity"], "phone": tags.get("phone") or tags.get("contact:phone"),
                       "speciality": tags.get("healthcare:speciality", "")})
    return sorted(places, key=lambda p: p["km"])

AUTO, OTHER = "My current location (auto)", "Other (type below)"
TOWNS = ["Cuddalore", "Manjakuppam, Cuddalore", "Pachayankuppam, Cuddalore", "Nellikuppam", "Panruti",
         "Chidambaram", "Virudhachalam", "Neyveli", "Villupuram", "Puducherry", "Chennai"]

def sidebar_map():
    with open("assets/pin.png", "rb") as f:
        pin = base64.b64encode(f.read()).decode()
    st.markdown(f"<img src='data:image/png;base64,{pin}' style='height:24px;vertical-align:middle;margin-right:8px'><b>Select location</b>", unsafe_allow_html=True)
    pick = st.selectbox("Select location", [AUTO, *TOWNS, OTHER], key="pick", label_visibility="collapsed")
    typed = st.text_input("Town or area", key="typed").strip() if pick == OTHER else ""
    st.session_state.city = typed or (pick if pick in TOWNS else "Cuddalore, Tamil Nadu")

def find_position():
    """Returns (latitude, longitude, label), or None while we still need the location."""
    manual = st.text_input("Wrong location? Type your town or area", key="override").strip()
    pick = st.session_state.get("pick", AUTO)
    if not manual and pick == AUTO:
        if "gps" not in st.session_state:
            if not st.checkbox("📍 Allow location to find doctors near me", key="allow"):
                return None
            data = get_geolocation()
            if data is None:
                st.info("Choose Allow when your browser asks for location.")
                return None
            if "coords" not in data:
                st.warning("Location was not shared. Type your town above, or pick it in the sidebar.")
                return None
            c = data["coords"]
            st.session_state.gps = (round(c["latitude"], 3), round(c["longitude"], 3))
        return (*st.session_state.gps, "your current location")
    place = manual or st.session_state.city
    here = locate(f"{place}, India")
    if not here:
        st.warning("Place not found. Try a nearby town name.")
        return None
    return (*here, place)

def pin_map(places):
    with open("assets/pin.png", "rb") as f:
        url = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    with Image.open("assets/pin.png") as img:
        w, h = img.size
    data = pd.DataFrame(places)[["name", "lat", "lon"]]
    data["icon"] = [{"url": url, "width": w, "height": h, "anchorY": h}] * len(data)
    layer = pdk.Layer("IconLayer", data=data, get_icon="icon", get_position=["lon", "lat"], get_size=36, pickable=True)
    view = pdk.data_utils.compute_view(data[["lon", "lat"]])
    view.zoom = min(view.zoom, 14)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=None, tooltip={"text": "{name}"}), height=300)

def directions_url(lat, lon, place):
    """Open Google Maps walking/driving directions from the selected origin to mapped coordinates."""
    params = {"api": 1, "origin": f"{lat},{lon}",
              "destination": f"{place['lat']},{place['lon']}", "travelmode": "driving", "dir_action": "navigate"}
    return "https://www.google.com/maps/dir/?" + urllib.parse.urlencode(params)

@st.fragment
def show(specialist="General Physician"):
    st.markdown("## Nearby doctors & hospitals")
    st.write(f"Suggested specialty: **{specialist}**")
    st.caption("Choose your location and select a facility to open turn-by-turn Google Maps navigation.")
    try:
        found = find_position()
        if not found:
            return
        lat, lon, label = found
        places = nearby(lat, lon)
    except Exception:
        st.warning("Location or map service unavailable. Try again or enter another area.")
        return
    st.caption(f"Showing results near {label}. Distances below are approximate straight-line distances, not driving distances.")
    if not places:
        st.info("No listed facilities found within 15 km. Search another area or contact a local hospital.")
        return
    word = specialist.split()[0].lower()[:6]
    top = sorted(places, key=lambda p: word not in p["speciality"].lower())[:8]
    st.info("OpenStreetMap listings may be incomplete. Call to confirm specialty, address and availability before travel.")
    map_col, list_col = st.columns([1.3, 1])
    with map_col:
        pin_map(top)
        st.caption("Select a destination from the list to launch Google Maps directions from the chosen origin.")
    with list_col:
        names = [f"{p['name']} — {p['type'].title()} · {p['km']:.1f} km" for p in top]
        selected = st.radio("Select a doctor or facility", range(len(top)), format_func=lambda i: names[i], key="doctor_destination")
        p = top[selected]
        st.markdown("### " + html.escape(p['name']))
        st.write("Specialty:", p['speciality'] or "Not listed — verify before visiting")
        if p['phone']:
            st.write("Phone:", p['phone'])
        st.link_button("🧭 Start navigation in Google Maps", directions_url(lat, lon, p), type="primary", use_container_width=True)
        st.caption("Google Maps provides the actual road route and turn-by-turn guidance; route and arrival time may change. Check destination before starting.")
    st.warning("Emergency in India: call 108. This educational prototype does not verify clinician availability.")
