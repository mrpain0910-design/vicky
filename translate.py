"""Translates on-screen text to the selected language. Importing this file switches it on."""
import re
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

CODES = {"தமிழ்": "ta", "हिन्दी": "hi", "తెలుగు": "te", "ಕನ್ನಡ": "kn", "മലയാളം": "ml"}

@st.cache_data(show_spinner=False, max_entries=5000)
def google(text, code):
    from deep_translator import GoogleTranslator
    return GoogleTranslator(source="en", target=code).translate(text) or text

def line(text, code):
    mark, body = re.match(r"(\s*(?:[#>•*\-]+\s+)?)(.*)", text).groups()
    body = body.replace("**", "")
    if not re.search("[A-Za-z]{2}", body) or "data:" in body:
        return text
    try:
        return mark + google(body, code)
    except Exception:
        return text  # show English if the service is unavailable

def tr(value):
    code = CODES.get(st.session_state.get("lang"))
    if not code or not isinstance(value, str):
        return value
    if re.search(r"</?[a-z][^>]*>", value):  # HTML: change only the visible text
        parts = re.split(r"(<style.*?</style>|<[^>]+>)", value, flags=re.S)
        return "".join(p if p.startswith("<") or not p.strip() else line(p, code) for p in parts)
    return "\n".join(line(x, code) for x in value.split("\n"))

TEXT = ["write", "markdown", "title", "header", "subheader", "caption", "text", "info", "success",
        "warning", "error", "metric", "button", "download_button", "form_submit_button", "link_button",
        "checkbox", "toggle", "text_input", "text_area", "number_input", "slider", "file_uploader",
        "camera_input", "expander", "progress", "date_input"]
CHOICES = ["radio", "selectbox", "multiselect", "select_slider"]

def wrap(func, name):
    def run(*args, **kwargs):
        args = list(args)
        if args and isinstance(args[0], DeltaGenerator):
            head, args = [args[0]], args[1:]
        else:
            head = []
        if name == "tabs" and args:
            args[0] = [tr(x) for x in args[0]]
        else:
            args = [tr(a) if i == 0 or name in ("write", "metric") else a for i, a in enumerate(args)]
        for k in ("label", "body", "help", "placeholder", "text", "value"):
            if k in kwargs and (k != "value" or name == "metric"):
                kwargs[k] = tr(kwargs[k])
        if name in CHOICES and "format_func" not in kwargs:
            kwargs["format_func"] = lambda x: tr(str(x))  # the real value stays in English
        return func(*head, *args, **kwargs)
    return run

if not getattr(st, "_translated", False):
    for name in TEXT + CHOICES + ["tabs"]:
        for target in (DeltaGenerator, st):
            if hasattr(target, name):
                setattr(target, name, wrap(getattr(target, name), name))
    st._translated = True
