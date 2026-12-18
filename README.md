PSA v2.1 PHASE B1 — INSTALLATION AND USE

IMPORTANT: Keep PSA_v1 and PSA_v2_phaseA unchanged. Create a NEW folder named PSA_v2_phaseB.

FILES
- PSA_v2_phaseB.py (rename to app.py)
- requirements_v2_phaseB.txt (rename to requirements.txt)
- Run_PSA_v2_phaseB.bat

WINDOWS INSTALLATION
1. Put the three files in the new PSA_v2_phaseB folder.
2. Open Command Prompt in that folder.
3. Run these commands one by one:
   py -m venv .venv
   .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
4. Double-click Run_PSA_v2_phaseB.bat, or run: streamlit run app.py

PHASE B1 FEATURES
- Upload high-symmetry parent/aristotype CIF and distorted/child CIF.
- Compare compositions, space groups, lattice parameters and volumes.
- Enter and record the parent-to-child basis transformation matrix and origin shift.
- Export both CIFs plus transformation notes as a ZIP handoff package.
- Open Bilbao Crystallographic Server AMPLIMODES and import its HTML/TXT report into PSA.

SCIENTIFIC LIMITATION
This is the parent/child preparation and external-engine handoff stage. It does NOT yet calculate irreducible representations, symmetry-mode amplitudes, or definitive Glazer notation locally. Do not treat the identity transformation as inferred or automatically correct. The parent aristotype, transformation convention and origin shift must be scientifically verified. AMPLIMODES is an established symmetry-mode analysis tool and requires both high- and low-symmetry structures plus their basis transformation.

REFERENCE
https://www.cryst.ehu.es/cryst/amplimodes.html
