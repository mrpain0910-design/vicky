AI SmartCare dashboard update

Run on Windows: double-click run.bat, or run python -m streamlit run app.py after installing requirements.

Changes: language selector is now in left sidebar. Health and skin results persist in session after analysis and use full-width result layout. Nearby facilities are sourced from OpenStreetMap via network; choose a facility and open Google Maps for actual driving directions. The map link uses the selected origin and destination coordinates; verify the pin and destination before travelling. GPS requires browser permission and a supported secure context; manual location is available. Google Maps is an external service and turn-by-turn navigation depends on device and connectivity. Other prediction modules retain their original implementation. Language selector retains existing translation coverage; not all result text is translated. Medical output is educational only.

Validation: Python syntax compilation only; no browser, network, or model inference testing was performed.
