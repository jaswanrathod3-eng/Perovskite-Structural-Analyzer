import io, json, math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
import spglib
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import ConvexHull, QhullError

APP_VERSION = "2.1.0-phaseB1"

# Space-group candidates are not definitive mode-analysis assignments.
SINGLE_TILTS = {
    221: ["a0 a0 a0"], 140: ["a0 a0 c-"], 127: ["a0 a0 c+"],
    167: ["a- a- a-"], 62: ["a- b+ a-"], 74: ["a- b0 a-"],
    204: ["a+ a+ a+"], 137: ["a+ a+ c-"], 59: ["a+ b+ c-", "a+ b- b-"],
    11: ["a+ b- c-", "a+ a- c-"], 71: ["a+ b+ c+", "a+ b+ b+"],
    139: ["a0 b+ b+"], 63: ["a0 b+ c-", "a0 b+ b-"],
    12: ["a0 b- c-"], 15: ["a0 b+ c-", "a- b- b-"], 128: ["a0 a0 c+"],
    87: ["a0 a0 c-"], 2: ["a- b- c-"],
}
DOUBLE_TILTS = {
    225: ["a0 a0 a0"], 148: ["a- a- a-"], 87: ["a0 a0 c-"],
    128: ["a0 a0 c+"], 12: ["a0 b- b-"], 14: ["a- a- c+"],
    2: ["a- b- c-"], 201: ["a+ a+ a+"], 15: ["a0 b+ c-"],
    134: ["a0 b+ b+"], 86: ["a+ a+ c-"], 48: ["a+ b+ c+"],
}
POLAR = {160: "a0 a0 a0", 161: "a- a- a-"}

def angle_deg(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-10 or n2 < 1e-10:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2)/(n1*n2), -1, 1))))


def parse_cif_upload(uploaded_file):
    """Parse a Streamlit UploadedFile from its contents, never as a filesystem path."""
    if uploaded_file is None:
        raise ValueError("Please upload a CIF file.")

    try:
        raw = uploaded_file.getvalue()
    except Exception as exc:
        raise ValueError("Could not read the uploaded file contents.") from exc

    if not raw:
        raise ValueError("The uploaded CIF file is empty.")

    if isinstance(raw, str):
        cif_text = raw
    else:
        # CIF files are normally UTF-8/ASCII. latin-1 is a safe fallback for
        # legacy text files and preserves every byte rather than crashing.
        try:
            cif_text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            cif_text = raw.decode("latin-1")

    try:
        structure = Structure.from_str(cif_text, fmt="cif")
    except Exception as exc:
        filename = getattr(uploaded_file, "name", "uploaded CIF")
        raise ValueError(
            f"Could not parse '{filename}' as a CIF file. "
            "Check that it is a valid CIF text file. Parser details: "
            f"{exc}"
        ) from exc

    if not len(structure):
        raise ValueError("The CIF contains no atomic sites.")
    return structure

def symmetry_info(structure, symprec):
    cell = (np.asarray(structure.lattice.matrix, float),
            np.asarray(structure.frac_coords, float),
            np.asarray([site.specie.Z for site in structure], dtype=int))
    ds = spglib.get_symmetry_dataset(cell, symprec=float(symprec))
    if ds is None:
        raise ValueError("spglib could not determine symmetry. Try a different symmetry tolerance.")
    def get(k):
        try:
            return getattr(ds, k)
        except AttributeError:
            return ds[k]
    sga = SpacegroupAnalyzer(structure, symprec=float(symprec))
    return str(get("international")), int(get("number")), str(get("pointgroup")), sga.get_crystal_system()

def neighbor_list(structure, center_index, element_set, cutoff):
    out = []
    center = structure[center_index]
    for nb in structure.get_neighbors(center, cutoff):
        if nb.specie.symbol in element_set:
            vec = np.asarray(nb.coords, float) - np.asarray(center.coords, float)
            out.append((float(nb.nn_distance), nb, vec))
    return sorted(out, key=lambda x: x[0])

def octahedral_data(structure, b_elements, x_elements, cutoff):
    rows = []
    for i, site in enumerate(structure):
        if site.specie.symbol not in b_elements:
            continue
        ns = neighbor_list(structure, i, x_elements, cutoff)
        row = {"B_site_index": i, "B_element": site.specie.symbol,
               "X_neighbors_within_cutoff": len(ns), "octahedron_found": len(ns) >= 6}
        if len(ns) < 6:
            row["warning"] = "Fewer than six X neighbours within cutoff; metrics not calculated."
            rows.append(row)
            continue
        d = np.asarray([n[0] for n in ns[:6]], dtype=float)
        vecs = np.asarray([n[2] for n in ns[:6]], dtype=float)
        mean_d = float(d.mean())
        pair_angles = np.asarray([angle_deg(vecs[a], vecs[b])
                                  for a in range(6) for b in range(a+1, 6)])
        pair_angles = pair_angles[np.isfinite(pair_angles)]
        cis = np.sort(pair_angles)[:12]
        angle_var = float(np.sum((cis-90.0)**2)/11.0) if len(cis) == 12 else np.nan
        delta = float(np.sqrt(np.mean(((d-mean_d)/mean_d)**2))) if mean_d > 0 else np.nan
        baur = float(np.mean(np.abs(d-mean_d))/mean_d) if mean_d > 0 else np.nan
        try:
            volume = float(ConvexHull(vecs).volume)
            l0 = float((3*volume/4)**(1/3)) if volume > 0 else np.nan
            qe = float(np.mean((d/l0)**2)) if np.isfinite(l0) and l0 > 0 else np.nan
        except (QhullError, ValueError, FloatingPointError):
            volume, l0, qe = np.nan, np.nan, np.nan
        row.update({
            "six_B_X_bond_lengths_A": ";".join(f"{v:.5f}" for v in d),
            "mean_B_X_A": mean_d, "min_B_X_A": float(d.min()), "max_B_X_A": float(d.max()),
            "bond_length_distortion_delta_d": delta,
            "bond_angle_variance_sigma2_deg2": angle_var,
            "quadratic_elongation_lambda": qe,
            "octahedron_volume_A3": volume,
            "ideal_octahedron_bond_length_l0_A": l0,
            "baur_distortion_index_D": baur,
            "distortion_index_DI": baur,
            "number_of_cis_X_B_X_angles": int(len(cis)),
        })
        rows.append(row)
    return pd.DataFrame(rows)

def bridge_data(structure, b_elements, x_elements, cutoff):
    rows = []
    for xi, xsite in enumerate(structure):
        if xsite.specie.symbol not in x_elements:
            continue
        bs = []
        for nb in structure.get_neighbors(xsite, cutoff):
            if nb.specie.symbol in b_elements:
                vec = np.asarray(nb.coords, float) - np.asarray(xsite.coords, float)
                bs.append((float(nb.nn_distance), nb, vec))
        bs.sort(key=lambda v: v[0])
        # All pairs are reported; >2 B neighbours at an X site are flagged.
        for p in range(len(bs)):
            for q in range(p+1, len(bs)):
                d1, n1, v1 = bs[p]; d2, n2, v2 = bs[q]
                angle = angle_deg(v1, v2)
                if not np.isfinite(angle):
                    continue
                bb = np.asarray(n2.coords, float) - np.asarray(n1.coords, float)
                unit = bb / max(np.linalg.norm(bb), 1e-12)
                rows.append({
                    "X_site_index": xi, "B1_element": n1.specie.symbol,
                    "B2_element": n2.specie.symbol, "B1_X_A": d1, "B2_X_A": d2,
                    "B_X_B_angle_deg": angle,
                    "straightening_required_deg": max(0.0, 180.0-angle),
                    "half_angle_tilt_proxy_deg": max(0.0, (180.0-angle)/2),
                    "B_B_dir_x": float(unit[0]), "B_B_dir_y": float(unit[1]), "B_B_dir_z": float(unit[2]),
                    "B_neighbours_at_X": len(bs),
                })
    df = pd.DataFrame(rows)
    if not df.empty:
        # These are Cartesian direction labels, not claimed pseudocubic axes.
        def direction_label(row):
            v = np.array([row.B_B_dir_x, row.B_B_dir_y, row.B_B_dir_z])
            return ["cartesian-x-like", "cartesian-y-like", "cartesian-z-like"][int(np.argmax(np.abs(v)))]
        df["approx_cartesian_direction"] = df.apply(direction_label, axis=1)
    return df

ANION_SYMBOLS = {"O", "F", "Cl", "Br", "I", "S", "Se", "Te", "N"}


def make_reference_cif(name):
    """Small ideal cubic perovskite fixtures for smoke-testing the interface."""
    if name == "Ideal cubic BaTiO3":
        species = ["Ba", "Ti", "O", "O", "O"]
    elif name == "Ideal cubic SrTiO3":
        species = ["Sr", "Ti", "O", "O", "O"]
    else:
        raise ValueError("Unknown reference structure.")
    coords = [[0, 0, 0], [0.5, 0.5, 0.5],
              [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
    a = 4.00 if name.endswith("BaTiO3") else 3.905
    structure = Structure(Lattice.cubic(a), species, coords)
    cif_text = structure.to(fmt="cif")
    handle = io.BytesIO(cif_text.encode("utf-8"))
    handle.name = name.replace(" ", "_") + ".cif"
    return handle


def site_occupancy_rows(structure):
    """Return a transparent per-site occupancy report, retaining mixed species."""
    rows = []
    for idx, site in enumerate(structure):
        species = site.species
        rows.append({
            "site_index": idx,
            "fractional_x": float(site.frac_coords[0]),
            "fractional_y": float(site.frac_coords[1]),
            "fractional_z": float(site.frac_coords[2]),
            "species_occupancies": "; ".join(
                f"{sp}: {float(occ):.4f}" for sp, occ in species.items()
            ),
            "total_occupancy": float(sum(species.values())),
            "is_ordered": bool(site.is_ordered),
        })
    return pd.DataFrame(rows)


def occupancy_element_totals(structure):
    totals = {}
    for site in structure:
        for sp, occ in site.species.items():
            symbol = sp.symbol
            totals[symbol] = totals.get(symbol, 0.0) + float(occ)
    return pd.DataFrame([{"element": k, "occupancy_weighted_site_count": v}
                         for k, v in sorted(totals.items())])


def role_assignment_candidates(structure, cutoff=3.2):
    """Conservative element-level role suggestions based on anion identity and CN.

    This is a heuristic, not a crystallographic Wyckoff/site-symmetry assignment.
    """
    element_symbols = sorted({sp.symbol for site in structure for sp in site.species})
    anions = [e for e in element_symbols if e in ANION_SYMBOLS]
    cations = [e for e in element_symbols if e not in anions]
    rows = []
    cn_by_element = {e: [] for e in cations}
    if anions:
        for site in structure:
            for sp, occ in site.species.items():
                if sp.symbol not in cations or float(occ) <= 0:
                    continue
                count = 0
                for nb in structure.get_neighbors(site, cutoff):
                    if any(nsp.symbol in anions and float(nocc) > 0
                           for nsp, nocc in nb.species.items()):
                        count += 1
                cn_by_element[sp.symbol].append(count)
    for e in element_symbols:
        if e in anions:
            role, confidence, reason = "X-site candidate", "High", "Recognized anion element; confirm chemistry."
        else:
            vals = cn_by_element.get(e, [])
            avg_cn = float(np.mean(vals)) if vals else np.nan
            if np.isfinite(avg_cn) and avg_cn >= 8:
                role, confidence = "A-site candidate", "Moderate"
                reason = f"Average anion coordination ≈ {avg_cn:.1f}; often compatible with A-site coordination."
            elif np.isfinite(avg_cn) and 4 <= avg_cn <= 7:
                role, confidence = "B/B′-site candidate", "Moderate"
                reason = f"Average anion coordination ≈ {avg_cn:.1f}; often compatible with B-site coordination."
            else:
                role, confidence = "Unresolved cation", "Low"
                reason = "Coordination heuristic is inconclusive; assign manually."
        vals = cn_by_element.get(e, [])
        rows.append({"element": e, "suggested_role": role, "confidence": confidence,
                     "mean_anion_coordination": float(np.mean(vals)) if vals else np.nan,
                     "basis_and_caveat": reason})
    return pd.DataFrame(rows)


def render_structure_3d(structure, height=520):
    """Interactive 3Dmol.js viewer; browser loads the viewer library from its CDN."""
    try:
        import py3Dmol
        view = py3Dmol.view(width=1000, height=height)
        view.addModel(structure.to(fmt="cif"), "cif")
        view.setStyle({"stick": {"radius": 0.18}, "sphere": {"scale": 0.28}})
        view.addUnitCell()
        view.zoomTo()
        components.html(view._make_html(), height=height, scrolling=False)
    except Exception as exc:
        st.warning(f"3D viewer could not be rendered: {exc}. The structural tables remain available.")


def run_analysis(uploaded_file, b_elements, x_elements, cutoff, symprec, kind):
    structure = parse_cif_upload(uploaded_file)
    if any(not site.is_ordered for site in structure):
        raise ValueError("This CIF contains partially occupied/disordered sites. This MVP stops rather than silently treating them as fully occupied. Occupancy-aware analysis is planned.")
    present = {site.specie.symbol for site in structure}
    missing = (set(b_elements) | set(x_elements)) - present
    if not b_elements or not x_elements:
        raise ValueError("Select at least one B-site element and one X-site element.")
    if missing:
        raise ValueError("Selected element(s) not found in CIF: " + ", ".join(sorted(missing)))
    sg, sgnum, point, crystal = symmetry_info(structure, symprec)
    octa = octahedral_data(structure, set(b_elements), set(x_elements), cutoff)
    bridges = bridge_data(structure, set(b_elements), set(x_elements), cutoff)
    valid = octa["distortion_index_DI"].dropna() if "distortion_index_DI" in octa else pd.Series(dtype=float)
    tilt_table = DOUBLE_TILTS if kind == "double" else SINGLE_TILTS
    candidates = tilt_table.get(sgnum, [])
    polar = POLAR.get(sgnum) if kind == "single" and not candidates else None
    if candidates:
        glazer = " OR ".join(candidates)
        caveat = ("Space-group-based candidate(s); parent-cell choice, setting and structural mode analysis "
                  "must be checked. Multiple candidates cannot be distinguished by space group alone.")
    elif polar:
        glazer = polar + " (polar rhombohedral perovskite context)"
        caveat = "Polar rhombohedral special case; verify structure type and parent-cell mode assignment."
    else:
        glazer = "Not assigned automatically"
        caveat = f"Space group #{sgnum} is not covered by this MVP lookup. A parent-cell rotation-mode analysis is needed."
    lat = structure.lattice
    summary = {
        "app_version": APP_VERSION, "filename": getattr(uploaded_file, "name", "uploaded.cif"),
        "perovskite_type": kind, "formula": structure.composition.reduced_formula,
        "number_of_sites": len(structure), "space_group": sg, "space_group_number": sgnum,
        "point_group": point, "crystal_system": crystal,
        "lattice_a_A": float(lat.a), "lattice_b_A": float(lat.b), "lattice_c_A": float(lat.c),
        "alpha_deg": float(lat.alpha), "beta_deg": float(lat.beta), "gamma_deg": float(lat.gamma),
        "volume_A3": float(lat.volume), "density_g_cm3": float(structure.density),
        "B_site_elements": list(b_elements), "X_site_elements": list(x_elements),
        "octahedra_found": int(octa["octahedron_found"].sum()) if not octa.empty else 0,
        "mean_bond_length_distortion_DI": float(valid.mean()) if len(valid) else None,
        "mean_B_X_B_angle_deg": float(bridges.B_X_B_angle_deg.mean()) if not bridges.empty else None,
        "mean_half_angle_tilt_proxy_deg": float(bridges.half_angle_tilt_proxy_deg.mean()) if not bridges.empty else None,
        "Glazer_candidate_from_space_group_only": glazer,
        "Glazer_caveat": caveat,
        "calculation_settings": {"B-X cutoff_A": cutoff, "symmetry_tolerance_A": symprec},
        "scientific_notes": [
            "The six shortest B-X contacts are used as an octahedral shell when at least six are within the selected cutoff.",
            "The half-angle proxy is (180 degrees - B-X-B angle)/2; it is a geometric proxy, not a complete Glazer mode decomposition.",
            "Direction labels are Cartesian approximations, not pseudocubic crystallographic axes.",
            "Glazer output is a space-group-based candidate, not a definitive assignment."
        ]
    }
    axial = (bridges.groupby("approx_cartesian_direction").agg(
        bridge_count=("B_X_B_angle_deg", "count"),
        mean_B_X_B_angle_deg=("B_X_B_angle_deg", "mean"),
        mean_half_angle_tilt_proxy_deg=("half_angle_tilt_proxy_deg", "mean")
    ).reset_index() if not bridges.empty else pd.DataFrame())
    return summary, octa, bridges, axial, structure

def calculate_geometric_factors(r_a, r_b, r_x):
    if min(r_a, r_b, r_x) <= 0:
        raise ValueError("All ionic radii must be positive.")
    t = (r_a + r_x) / (math.sqrt(2.0) * (r_b + r_x))
    mu = r_b / r_x
    return float(t), float(mu)


def make_plot(octa, bridges):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    if not bridges.empty:
        axes[0,0].hist(bridges["B_X_B_angle_deg"].dropna(), bins=15)
        axes[0,0].set_title("B–X–B angle distribution")
        axes[0,0].set_xlabel("Angle (degrees)")
        axes[0,1].hist(bridges["half_angle_tilt_proxy_deg"].dropna(), bins=15)
        axes[0,1].set_title("Half-angle tilt proxy")
        axes[0,1].set_xlabel("Degrees")
    else:
        for ax in axes[0]:
            ax.text(.5,.5,"No B–X–B bridges found",ha="center",va="center")
            ax.set_axis_off()
    metrics = [
        ("bond_length_distortion_delta_d", "Bond-length distortion"),
        ("baur_distortion_index_D", "Baur distortion index D"),
    ]
    for ax, (col, title) in zip(axes[1], metrics):
        vals = pd.to_numeric(octa[col], errors="coerce").dropna() if col in octa else pd.Series(dtype=float)
        if len(vals):
            ax.hist(vals, bins=15)
            ax.set_title(title)
        else:
            ax.text(.5,.5,"No valid values",ha="center",va="center")
            ax.set_axis_off()
    fig.tight_layout()
    return fig

st.set_page_config(page_title="PSA | Perovskite Structural Analyzer", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1450px;}
[data-testid="stMetric"] {background: rgba(100,120,160,.08); padding: 14px; border-radius: 12px;}
.psa-sub {color: #8b95a5; font-size: .92rem;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🔬 PSA")
    st.caption("Perovskite Structural Analyzer")
    st.divider()
    st.markdown("**Analysis settings**")
    kind_label = st.selectbox("Structure family", ["Single perovskite (ABX₃)", "Double perovskite (A₂BB′X₆)"])
    kind = "single" if kind_label.startswith("Single") else "double"
    cutoff = st.number_input("B–X neighbour cutoff (Å)", min_value=0.5, max_value=8.0, value=3.2, step=0.1)
    symprec = st.number_input("Symmetry tolerance (Å)", min_value=0.0001, max_value=0.5, value=0.01, format="%.4f")
    st.caption("Cutoff and symmetry tolerance are user-selected analysis settings.")

st.title("Perovskite Structural Analyzer")
st.markdown('<p class="psa-sub">A research-oriented CIF analysis prototype built around your v2.2 scientific workflow.</p>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["① Upload & configure", "② Results", "③ 3D & site analysis", "④ About & limitations", "⑤ Symmetry modes (Phase B)"])
with tab1:
    st.subheader("Upload crystal structure")
    sample_choice = st.selectbox("Or load a built-in test structure", ["None", "Ideal cubic BaTiO3", "Ideal cubic SrTiO3"])
    uploaded_file = st.file_uploader("Choose a CIF file", type=["cif"])
    uploaded = uploaded_file if uploaded_file is not None else (make_reference_cif(sample_choice) if sample_choice != "None" else None)
    if uploaded:
        try:
            preview = parse_cif_upload(uploaded)
            elements = sorted({sp.symbol for site in preview for sp in site.species})
            disordered = any(not site.is_ordered for site in preview)
            if disordered:
                st.warning("Disorder detected. PSA v2 reports site occupancies and element totals. The current geometric octahedral/tilt calculations are still limited to fully ordered structures; they are not occupancy-weighted yet.")
            c1,c2,c3 = st.columns(3)
            c1.metric("Reduced formula", preview.composition.reduced_formula)
            c2.metric("Atomic sites", len(preview))
            c3.metric("Elements detected", len(elements))
            st.write("Detected elements:", ", ".join(elements))
            st.session_state["psa_preview_structure"] = preview
            st.session_state["psa_site_occupancy"] = site_occupancy_rows(preview)
            st.session_state["psa_element_occupancy"] = occupancy_element_totals(preview)
            st.markdown("**Automatic element-role suggestions (heuristic)**")
            st.dataframe(role_assignment_candidates(preview, cutoff), use_container_width=True, hide_index=True)
            st.caption("Suggestions use anion identity and local coordination only. They are not definitive Wyckoff-site assignments; verify and correct the selections below.")
            st.info("Confirm which elements occupy the B and X sites. For double perovskites, select both B and B′ elements.")
            b_default = [e for e in elements if e not in ("O","F","Cl","Br","I","S","Se","Te")]
            x_default = [e for e in elements if e in ("O","F","Cl","Br","I","S","Se","Te")]
            b_sel = st.multiselect("B-site element(s)", elements, default=b_default)
            x_sel = st.multiselect("X-site element(s)", elements, default=x_default)
            if st.button("Run structural analysis", type="primary", use_container_width=True):
                with st.spinner("Analysing crystallographic structure..."):
                    try:
                        if any(not site.is_ordered for site in preview):
                            raise ValueError("Occupancy report is available in the 3D & site analysis tab. Geometric octahedral/tilt analysis requires an ordered CIF in this Phase A build; occupancy-weighted geometry is a later validated increment.")
                        result = run_analysis(uploaded, b_sel, x_sel, cutoff, symprec, kind)
                        st.session_state["psa_result"] = result[:4]
                        st.session_state["psa_formula"] = result[0]["formula"]
                        st.success("Analysis completed.")
                    except Exception as exc:
                        st.error(f"Analysis could not be completed: {exc}")
        except Exception as exc:
            st.error(f"Could not read CIF: {exc}")

with tab2:
    saved = st.session_state.get("psa_result")
    if not saved:
        st.info("Upload a CIF and run an analysis to see results here.")
    else:
        summary, octa, bridges, axial = saved
        st.subheader(f"Analysis results — {summary['formula']}")
        a,b,c,d = st.columns(4)
        a.metric("Space group", summary["space_group"])
        b.metric("Space-group no.", summary["space_group_number"])
        c.metric("Octahedra found", summary["octahedra_found"])
        d.metric("Crystal system", summary["crystal_system"].title())
        st.markdown("#### Glazer tilt candidate")
        st.write(summary["Glazer_candidate_from_space_group_only"])
        st.warning(summary["Glazer_caveat"])
        m1,m2,m3 = st.columns(3)
        m1.metric("Mean B–X–B angle", "—" if summary["mean_B_X_B_angle_deg"] is None else f"{summary['mean_B_X_B_angle_deg']:.3f}°")
        m2.metric("Mean half-angle proxy", "—" if summary["mean_half_angle_tilt_proxy_deg"] is None else f"{summary['mean_half_angle_tilt_proxy_deg']:.3f}°")
        m3.metric("Mean Baur D", "—" if summary["mean_bond_length_distortion_DI"] is None else f"{summary['mean_bond_length_distortion_DI']:.6f}")
        with st.expander("Crystallographic details", expanded=True):
            st.json({k:v for k,v in summary.items() if k not in ("scientific_notes",)})
        st.markdown("#### Octahedral distortion by B site")
        st.dataframe(octa, use_container_width=True)
        st.markdown("#### B–X–B bridge geometry")
        st.dataframe(bridges, use_container_width=True)
        st.markdown("#### Direction summary")
        st.dataframe(axial, use_container_width=True)
        fig = make_plot(octa, bridges)
        st.pyplot(fig, use_container_width=True)
        st.download_button("Download summary JSON", json.dumps(summary, indent=2), file_name=f"{summary['formula']}_PSA_summary.json", mime="application/json")
        st.download_button("Download octahedra CSV", octa.to_csv(index=False), file_name="PSA_octahedra.csv", mime="text/csv")
        st.download_button("Download B-X-B bridges CSV", bridges.to_csv(index=False), file_name="PSA_bridges.csv", mime="text/csv")
        st.download_button("Download direction summary CSV", axial.to_csv(index=False), file_name="PSA_direction_summary.csv", mime="text/csv")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=250, bbox_inches="tight")
        st.download_button("Download graphs (PNG)", buf.getvalue(), file_name="PSA_analysis_graphs.png", mime="image/png")

with tab3:
    st.subheader("Interactive crystal structure")
    preview_structure = st.session_state.get("psa_preview_structure")
    if preview_structure is None:
        st.info("Upload a CIF in the first tab to view the structure.")
    else:
        render_structure_3d(preview_structure)
        st.markdown("#### Site occupancy report")
        occ_df = st.session_state.get("psa_site_occupancy", pd.DataFrame())
        el_df = st.session_state.get("psa_element_occupancy", pd.DataFrame())
        st.dataframe(occ_df, use_container_width=True, hide_index=True)
        st.markdown("#### Occupancy-weighted element totals")
        st.dataframe(el_df, use_container_width=True, hide_index=True)
        st.download_button("Download site occupancy CSV", occ_df.to_csv(index=False), file_name="PSA_site_occupancy.csv", mime="text/csv")
        st.download_button("Download element occupancy CSV", el_df.to_csv(index=False), file_name="PSA_element_occupancy.csv", mime="text/csv")
    st.divider()
    st.subheader("Goldschmidt tolerance and octahedral factors")
    st.caption("Enter ionic radii in Å for the chosen oxidation states and coordination environments. PSA does not guess oxidation states or silently select radii.")
    ra_col, rb_col, rx_col = st.columns(3)
    ra = ra_col.number_input("A-site ionic radius rA (Å)", min_value=0.01, max_value=3.0, value=1.61, step=0.01, key="psa_ra")
    rb = rb_col.number_input("B-site ionic radius rB (Å)", min_value=0.01, max_value=3.0, value=0.605, step=0.005, format="%.3f", key="psa_rb")
    rx = rx_col.number_input("X-site ionic radius rX (Å)", min_value=0.01, max_value=3.0, value=1.40, step=0.01, key="psa_rx")
    t_factor, oct_factor = calculate_geometric_factors(ra, rb, rx)
    f1, f2 = st.columns(2)
    f1.metric("Goldschmidt tolerance factor, t", f"{t_factor:.4f}")
    f2.metric("Octahedral factor, μ", f"{oct_factor:.4f}")
    st.caption("Equations: t = (rA + rX) / [√2(rB + rX)]; μ = rB/rX. These values are only as reliable as the radii, oxidation states and coordination assumptions entered by the user.")

with tab4:
    st.subheader("About this prototype")
    st.markdown("""
**PSA v2.1 Phase B1** extends the first runnable application prototype based on the supplied Perovskite Tilt + Pseudocubic Analyzer v2.2.

**Included now**
- CIF upload and element detection
- Built-in ideal cubic BaTiO₃ and SrTiO₃ test structures (software smoke tests, not experimental reference data)
- Interactive 3D structure viewer (3Dmol.js)
- Heuristic element-role suggestions with confidence and manual confirmation
- Site-level partial occupancies and occupancy-weighted elemental totals
- User-entered Goldschmidt tolerance factor and octahedral factor
- Manual B-site and X-site selection
- Space-group and crystal-system detection
- Space-group-based Glazer candidates for selected single/double perovskite cases
- Six-shortest-contact octahedral metrics
- B–X–B angles and half-angle geometric proxies
- Tables, plots, JSON and CSV exports

**Not yet included**
- Definitive Wyckoff-aware A/B/B′/X assignment (current suggestions are heuristic)
- Occupancy-weighted bond geometry, octahedral distortion and tilt metrics (current occupancy feature reports compositions and site occupancies)
- Local irreducible-representation decomposition and definitive Glazer assignment (Phase B1 prepares an AMPLIMODES handoff)
- Layered, vacancy-ordered and other extended perovskite families
- User accounts, cloud projects, AI assistant and external materials databases

**Scientific caution:** The current B–X cutoff controls neighbour selection. The six shortest contacts are treated as an octahedral shell only when six are found. The reported half-angle is a geometric proxy and is not a complete rotation-mode analysis. Cartesian direction labels are not crystallographic pseudocubic axes. Always inspect the structure and validate against suitable reference methods before publication.
""")
    st.caption("Open-source prototype. This is a local application; it is not yet a hosted multi-user service or mobile app. The 3D viewer requires the browser to access the 3Dmol.js CDN.")


# -----------------------------------------------------------------------------
# PSA v2.1 Phase B1: parent/child structure preparation and AMPLIMODES handoff.
# This is deliberately a validated workflow bridge, not a fabricated local
# irreducible-representation decomposition.
# -----------------------------------------------------------------------------

def _read_uploaded_structure(file_obj, label):
    if file_obj is None:
        return None
    raw = file_obj.getvalue()
    if not raw:
        raise ValueError(f"{label} CIF is empty.")
    try:
        text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    try:
        return Structure.from_str(text, fmt="cif")
    except Exception as exc:
        raise ValueError(f"Could not parse {label} CIF: {exc}") from exc


def _sg_and_lattice_report(structure, symprec):
    sg, num, point, crystal = symmetry_info(structure, symprec)
    lat = structure.lattice
    return {
        "formula": structure.composition.reduced_formula,
        "sites": len(structure), "space_group": sg, "space_group_number": num,
        "crystal_system": crystal, "a_A": lat.a, "b_A": lat.b, "c_A": lat.c,
        "alpha_deg": lat.alpha, "beta_deg": lat.beta, "gamma_deg": lat.gamma,
        "volume_A3": lat.volume,
    }


def _plain_text_from_html(raw_bytes):
    import re
    try:
        html = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        html = str(raw_bytes)
    html = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h[1-6])>", "\n", html)
    return re.sub(r"<[^>]+>", " ", html).replace("&nbsp;", " ").replace("&amp;", "&")


with tab5:
    st.subheader("Parent-cell and symmetry-mode workspace")
    st.markdown("""
This Phase B1 workspace prepares the two structures and crystallographic setting
needed for a genuine symmetry-mode decomposition. Upload **both** structures:

- **Parent / aristotype CIF:** the chosen high-symmetry reference (for example, cubic Pm-3m).
- **Distorted / child CIF:** your experimental or calculated structure.

The parent choice and basis transformation are scientific inputs. PSA will not
silently guess them from the child space group.
""")
    pcol, ccol = st.columns(2)
    with pcol:
        parent_file = st.file_uploader("Parent / high-symmetry CIF", type=["cif"], key="psa_parent_cif")
    with ccol:
        child_file = st.file_uploader("Distorted / low-symmetry CIF", type=["cif"], key="psa_child_cif")

    parent_struct = child_struct = None
    if parent_file is not None and child_file is not None:
        try:
            parent_struct = _read_uploaded_structure(parent_file, "Parent")
            child_struct = _read_uploaded_structure(child_file, "Distorted")
            if any(not site.is_ordered for site in parent_struct) or any(not site.is_ordered for site in child_struct):
                st.warning("At least one structure contains partial occupancies/disorder. This Phase B1 handoff does not resolve occupational order parameters; use an appropriate ordered supercell or specialist mode-analysis workflow.")
            pinfo = _sg_and_lattice_report(parent_struct, symprec)
            cinfo = _sg_and_lattice_report(child_struct, symprec)
            st.markdown("#### Structure comparison")
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Parent structure**")
                st.json(pinfo)
            with d2:
                st.markdown("**Distorted structure**")
                st.json(cinfo)
            if parent_struct.composition.element_composition != child_struct.composition.element_composition:
                st.warning("The parent and child compositions differ. Check whether this is intentional (for example, vacancy/order/displacive transition) before running a displacive-only mode decomposition.")
            else:
                st.success("Elemental compositions are consistent. This alone does not prove that the parent-child mapping is correct.")

            st.markdown("#### Parent-to-child basis transformation")
            st.caption("Enter the integer 3×3 transformation matrix and origin shift in fractional coordinates using the convention required by the selected external mode-analysis tool. The default identity matrix is only a placeholder—not an inferred transformation.")
            matrix = []
            defaults = [[1,0,0],[0,1,0],[0,0,1]]
            for ri in range(3):
                cols = st.columns(3)
                row = []
                for ci in range(3):
                    row.append(int(cols[ci].number_input(f"P{ri+1}{ci+1}", min_value=-8, max_value=8, value=defaults[ri][ci], step=1, key=f"psa_bmat_{ri}_{ci}")))
                matrix.append(row)
            shifts = st.columns(3)
            origin = [float(shifts[i].number_input(f"Origin shift {['x','y','z'][i]}", min_value=-2.0, max_value=2.0, value=0.0, step=0.05, format="%.3f", key=f"psa_borg_{i}")) for i in range(3)]
            det = float(np.linalg.det(np.asarray(matrix, dtype=float)))
            st.write(f"Transformation determinant: **{det:.0f}**")
            if abs(det) < 1e-8:
                st.error("The transformation matrix is singular. Change it before exporting.")
            else:
                st.info("Confirm the matrix direction, basis convention and origin shift against the AMPLIMODES input instructions. A valid determinant does not prove the chosen setting is correct.")

            st.markdown("#### Export the mode-analysis input package")
            import zipfile
            package = io.BytesIO()
            readme = f"""PSA v2.1 Phase B1 — symmetry-mode handoff\n\nParent: {pinfo['formula']} | {pinfo['space_group']} (No. {pinfo['space_group_number']})\nChild: {cinfo['formula']} | {cinfo['space_group']} (No. {cinfo['space_group_number']})\n\nParent-to-child transformation matrix (entered by user):\n{np.asarray(matrix, dtype=int)}\nOrigin shift (fractional, entered by user): {origin}\n\nIMPORTANT:\n1. Verify that the parent is the physically appropriate aristotype for this phase transition.\n2. Verify the transformation matrix convention and origin shift in AMPLIMODES.\n3. The identity matrix is not automatically correct for tilted perovskites with enlarged cells.\n4. AMPLIMODES requires high- and low-symmetry structures plus the transformation relating their bases.\n5. This package is a preparation bundle; it does not itself contain symmetry-mode amplitudes or a definitive Glazer assignment.\n\nSuggested external tool: https://www.cryst.ehu.es/cryst/amplimodes.html\n"""
            with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("parent_high_symmetry.cif", parent_struct.to(fmt="cif"))
                zf.writestr("distorted_low_symmetry.cif", child_struct.to(fmt="cif"))
                zf.writestr("PSA_mode_handoff_notes.txt", readme)
                zf.writestr("transformation_matrix.txt", "# Rows shown as entered; confirm convention in AMPLIMODES\n" + np.array2string(np.asarray(matrix, dtype=int)) + "\n# origin shift (fractional)\n" + " ".join(f"{v:.6f}" for v in origin) + "\n")
            st.download_button("Download parent–child mode-analysis package (.zip)", package.getvalue(), file_name="PSA_PhaseB_mode_handoff.zip", mime="application/zip", type="primary")
            st.link_button("Open Bilbao AMPLIMODES", "https://www.cryst.ehu.es/cryst/amplimodes.html")
        except Exception as exc:
            st.error(f"Could not prepare parent–child comparison: {exc}")
    else:
        st.info("Upload both parent and distorted CIF files to enable comparison and export.")

    st.divider()
    st.markdown("#### Import an external symmetry-mode report")
    st.caption("After running AMPLIMODES, upload its HTML/text output here to keep the report alongside your PSA analysis. PSA displays the report; it does not reinterpret undocumented output fields or invent a Glazer notation.")
    mode_report = st.file_uploader("AMPLIMODES report (HTML or TXT)", type=["html", "htm", "txt"], key="psa_mode_report")
    if mode_report is not None:
        raw_report = mode_report.getvalue()
        report_text = _plain_text_from_html(raw_report) if mode_report.name.lower().endswith((".html", ".htm")) else raw_report.decode("utf-8", errors="replace")
        st.text_area("Imported symmetry-mode report", report_text, height=360)
        st.download_button("Download imported report text", report_text, file_name="PSA_imported_symmetry_mode_report.txt", mime="text/plain")

    st.markdown("#### What Phase B1 can and cannot conclude")
    st.success("Available: parent/child CIF comparison, symmetry/lattice summaries, explicit transformation and origin-shift recording, and a reproducible handoff package for AMPLIMODES.")
    st.warning("Not yet automated: parent-aristotype discovery, atom-by-atom supercell mapping, irreducible-representation decomposition, rotation-mode amplitude extraction, and definitive Glazer assignment. These require a verified mode-analysis engine and validated test structures.")
