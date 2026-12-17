import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.graph_objects as go
from datetime import datetime
from CoolProp.CoolProp import PropsSI
from sklearn.ensemble import RandomForestClassifier

# ==============================================================================
# 1. CONFIGURATION DE LA PAGE
# ==============================================================================
st.set_page_config(
    page_title="Supervision Frigorifique & IA",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

DB_FILE = "pannes_froid.db"
CSV_FILE = "donnees_powerbi.csv"

# ==============================================================================
# 2. CSS PERSONNALISÉ (Thème industriel bleu nuit + Responsive Mobile/PC)
# ==============================================================================
st.markdown("""
<style>
    .stApp {
        background-color: #0b1628;
        color: #f1f5f9;
    }
    .card {
        background: #112240;
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .status-ok {
        background: linear-gradient(135deg, #0d3b38 0%, #0f293a 100%);
        border: 1px solid #14b8a6;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .status-alert {
        background: linear-gradient(135deg, #4c1d24 0%, #2a1829 100%);
        border: 1px solid #f43f5e;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-ok {
        background-color: #10b981;
        color: #ffffff;
        padding: 2px 10px;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 700;
    }
    .badge-alert {
        background-color: #f43f5e;
        color: #ffffff;
        padding: 2px 10px;
        border-radius: 10px;
        font-size: 12px;
        font-weight: 700;
    }
    .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 7px 0;
        border-bottom: 1px solid #1e3a5f;
        font-size: 14px;
    }
    .metric-row:last-child { border-bottom: none; }
    .ia-bar-bg {
        background-color: #1e3a5f;
        border-radius: 8px;
        height: 8px;
        width: 100%;
        margin-top: 4px;
        margin-bottom: 10px;
        overflow: hidden;
    }
    .ia-bar-fill {
        background: linear-gradient(90deg, #38bdf8, #14b8a6);
        height: 100%;
        border-radius: 8px;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.5rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }
        h2 { font-size: 1.35rem !important; }
        .card { padding: 12px !important; }
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. BASE DE DONNÉES SQLITE
# ==============================================================================
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS releves (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date_heure TEXT,
            type_installation TEXT,
            fluide TEXT,
            p_bp_bar REAL,
            p_hp_bar REAL,
            t_evap_sat REAL,
            t_asp REAL,
            surchauffe REAL,
            t_cond_sat REAL,
            t_liq REAL,
            sous_refroidissement REAL,
            t_amb REAL,
            t_local REAL,
            t_refoulement REAL,
            t_soufflage REAL,
            humidite_rel REAL,
            intensite_a REAL,
            tension_v REAL,
            etat_compresseur TEXT,
            etat_degivrage TEXT,
            etat_securites TEXT,
            delta_t_cond REAL,
            delta_t_evap REAL,
            delta_t_air_evap REAL,
            etat_bp_auto TEXT,
            etat_hp_auto TEXT,
            diagnostic_thermo TEXT,
            prediction_ia TEXT,
            recommandation TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ==============================================================================
# 4. MODULE IA : DATASET SYNTHÉTIQUE & RANDOM FOREST
# ==============================================================================
CLASSES_PANNES = [
    "Fonctionnement normal",
    "Famille 1 : Détendeur trop petit",
    "Famille 2 : Manque de charge",
    "Famille 3 : Pré-détente",
    "Famille 4 : Évaporateur trop petit",
    "Famille 5 : Compresseur trop petit",
    "Famille 6 : Incondensables",
    "Famille 7 : Excès de charge",
    "Famille 8 : Condenseur trop petit",
]

@st.cache_resource
def entrainer_modele_ia():
    """Génère 2250 exemples synthétiques cohérents avec le cours et entraîne un RandomForest."""
    rng = np.random.default_rng(42)
    X, y = [], []
    n_par_classe = 250

    for _ in range(n_par_classe):
        # 0 : Normal
        X.append([0, 0, rng.uniform(4.5, 8.5), rng.uniform(3.5, 7.5), 0, 0, 0])
        y.append(CLASSES_PANNES[0])
        # 1 : Détendeur trop petit
        X.append([-1, 0, rng.uniform(8.6, 18.0), rng.uniform(3.6, 7.5), 0, 0, 0])
        y.append(CLASSES_PANNES[1])
        # 2 : Manque de charge
        X.append([-1, 0, rng.uniform(8.6, 20.0), rng.uniform(0.0, 3.5), 0, 0, 0])
        y.append(CLASSES_PANNES[2])
        # 3 : Pré-détente
        X.append([-1, 0, rng.uniform(8.6, 18.0), rng.uniform(3.6, 7.5), 1, 0, 0])
        y.append(CLASSES_PANNES[3])
        # 4 : Évaporateur trop petit
        X.append([-1, 0, rng.uniform(1.0, 8.4), rng.uniform(3.5, 7.5), 0, 0, 0])
        y.append(CLASSES_PANNES[4])
        # 5 : Compresseur trop petit
        X.append([1, 0, rng.uniform(3.0, 10.0), rng.uniform(3.5, 7.5), 0, 0, 0])
        y.append(CLASSES_PANNES[5])
        # 6 : Incondensables
        X.append([1, 1, rng.uniform(4.0, 9.0), rng.uniform(3.5, 7.5), 0, 1, 0])
        y.append(CLASSES_PANNES[6])
        # 7 : Excès de charge
        X.append([1, 1, rng.uniform(3.0, 8.0), rng.uniform(7.6, 14.0), 0, 0, 0])
        y.append(CLASSES_PANNES[7])
        # 8 : Condenseur trop petit
        X.append([1, 1, rng.uniform(4.0, 10.0), rng.uniform(1.5, 7.4), 0, 0, 1])
        y.append(CLASSES_PANNES[8])

    modele = RandomForestClassifier(n_estimators=150, random_state=42)
    modele.fit(np.array(X), np.array(y))
    return modele

def predire_panne_ia(res):
    modele = entrainer_modele_ia()
    bp_map = {"Faible": -1, "Normale": 0, "Élevée": 1}
    x_obs = np.array([[
        bp_map.get(res["etat_bp_auto"], 0),
        1 if res["etat_hp_auto"] == "Élevée" else 0,
        res["surchauffe"],
        res["sous_refroidissement"],
        1 if res["dt_ligne_liq"] else 0,
        1 if res["test_incondensables"] == "Positif" else 0,
        1 if res["delta_t_cond"] > (15.0 + res["tol_cond"]) else 0,
    ]])
    probas = modele.predict_proba(x_obs)[0]
    indices = np.argsort(probas)[::-1][:3]
    return [(modele.classes_[i], round(probas[i] * 100, 1)) for i in indices]

# ==============================================================================
# 5. RÉFÉRENTIEL, VALIDATION PHYSIQUE & MOTEUR DE DIAGNOSTIC
# ==============================================================================
PLAGES_EVAP = {
    "Climatisation": (0.0, 7.0),
    "Froid commercial positif": (-10.0, -2.0),
    "Froid commercial négatif": (-30.0, -18.0),
}

def evaluer_bp_hp_auto(type_inst, t_evap_sat, delta_t_cond, tol_evap=0.5, tol_cond=1.0):
    """Détermine l'état BP/HP avec marge de tolérance (incertitude capteur)."""
    t_min, t_max = PLAGES_EVAP[type_inst]
    if t_evap_sat < (t_min - tol_evap):
        etat_bp = "Faible"
    elif t_evap_sat > (t_max + tol_evap):
        etat_bp = "Élevée"
    else:
        etat_bp = "Normale"

    etat_hp = "Élevée" if delta_t_cond > (15.0 + tol_cond) else "Normale/Faible"
    return etat_bp, etat_hp

def verifier_coherence_physique(params, t_evap_sat, t_cond_sat, surchauffe, sous_refroidissement, taux_compression):
    """Vérifie que les mesures saisies sont physiquement possibles et logiques."""
    erreurs, avertissements = [], []

    # Erreurs bloquantes (physiquement impossibles)
    if params["p_hp_bar"] <= params["p_bp_bar"]:
        erreurs.append("Incohérence : La pression HP doit être strictement supérieure à la pression BP.")
    if params["t_ref"] <= t_cond_sat:
        erreurs.append(f"Incohérence : T° refoulement ({params['t_ref']} °C) doit être > T° condensation ({t_cond_sat} °C).")
    if t_cond_sat <= params["t_amb"]:
        erreurs.append(f"Incohérence : T° condensation ({t_cond_sat} °C) doit être > T° ambiante ({params['t_amb']} °C).")
    if t_evap_sat >= params["t_local"]:
        erreurs.append(f"Incohérence : T° évaporation ({t_evap_sat} °C) doit être < T° local ({params['t_local']} °C).")

    # Avertissements (valeurs suspectes)
    if surchauffe < 0:
        avertissements.append(f"Surchauffe négative ({surchauffe} K) : vérifiez la sonde d'aspiration ou la BP.")
    elif surchauffe > 30:
        avertissements.append(f"Surchauffe très élevée ({surchauffe} K) : vérifiez les unités ou une inversion de sonde.")
    if sous_refroidissement < 0:
        avertissements.append(f"Sous-refroidissement négatif ({sous_refroidissement} K) : vérifiez la sonde ligne liquide ou la HP.")
    elif sous_refroidissement > 20:
        avertissements.append(f"Sous-refroidissement très élevé ({sous_refroidissement} K) : vérifiez la saisie.")
    if taux_compression < 1.5 or taux_compression > 12:
        avertissements.append(f"Taux de compression inhabituel ({taux_compression}) : vérifiez les pressions BP/HP.")

    return erreurs, avertissements

def executer_diagnostic(params):
    p_bp_abs = (params["p_bp_bar"] + 1.01325) * 1e5
    p_hp_abs = (params["p_hp_bar"] + 1.01325) * 1e5

    t_evap_sat = round(PropsSI("T", "P", p_bp_abs, "Q", 1, params["fluide"]) - 273.15, 1)
    t_cond_sat = round(PropsSI("T", "P", p_hp_abs, "Q", 0, params["fluide"]) - 273.15, 1)

    surchauffe = round(params["t_asp"] - t_evap_sat, 1)
    sous_refroidissement = round(t_cond_sat - params["t_liq"], 1)
    delta_t_cond = round(t_cond_sat - params["t_amb"], 1)
    delta_t_evap = round(params["t_local"] - t_evap_sat, 1)
    taux_compression = round(p_hp_abs / p_bp_abs, 1)

    delta_t_air_evap = (
        round(params["t_local"] - params["t_soufflage"], 1)
        if params["use_evap"] and params["t_soufflage"] is not None else None
    )

    # Validation de cohérence physique en amont
    erreurs_physiques, avertissements_physiques = verifier_coherence_physique(
        params, t_evap_sat, t_cond_sat, surchauffe, sous_refroidissement, taux_compression
    )

    tol = params["tol_capteur"]
    tol_cond = params["tol_cond"]

    if params["mode_bp_hp"] == "Automatique":
        etat_bp, etat_hp = evaluer_bp_hp_auto(
            params["type_installation"], t_evap_sat, delta_t_cond, tol, tol_cond
        )
    else:
        etat_bp = params["etat_bp_manuel"]
        etat_hp = params["etat_hp_manuel"]

    famille_panne = None
    alertes, recs = [], []

    # 1. Vérification des états logiques prioritaires
    if params["use_etats"] and params["etat_secu"] != "OK (Normales)":
        alertes.append(f"ARRÊT SÉCURITÉ : {params['etat_secu']}")
        recs.append("Vérifier la cause avant réarmement.")
    elif params["use_etats"] and params["etat_degiv"] == "Actif":
        alertes.append("Cycle de dégivrage en cours")
        recs.append("Attendre la fin du dégivrage.")
    elif params["use_etats"] and params["etat_comp"] == "Arrêt":
        alertes.append("Installation à l'arrêt normal")
        recs.append("Aucune alerte active.")
    else:
        # 2. Arbre de décision des 8 grandes familles (Cours M.C. Zaghdoudi)
        if etat_hp == "Élevée":
            if params["test_incondensables"] == "Positif":
                famille_panne = "Famille 6 : Incondensables"
                alertes.append("HP élevée, bon S/R apparent, test des incondensables positif.")
                recs.append("Purger les incondensables du circuit (récupération / tirage au vide).")
            elif sous_refroidissement > (7.0 + tol):
                famille_panne = "Famille 7 : Excès de charge"
                alertes.append(f"HP élevée, S/R très élevé ({sous_refroidissement} K > {7.0 + tol} K).")
                recs.append("Récupérer l'excédent de fluide frigorigène.")
            else:
                famille_panne = "Famille 8 : Condenseur trop petit"
                if params["dt_air_cond"] == "Faible":
                    alertes.append("HP élevée, S/R normal à faible, Δθ air faible (condenseur encrassé).")
                    recs.append("Nettoyer les ailettes du condenseur.")
                elif params["dt_air_cond"] == "Grand":
                    alertes.append("HP élevée, S/R normal à faible, Δθ air grand (manque de débit d'air).")
                    recs.append("Vérifier le ventilateur, la courroie ou l'obstruction d'air du condenseur.")
                else:
                    alertes.append(f"HP élevée (ΔT cond = {delta_t_cond} K), S/R normal à faible.")
                    recs.append("Contrôler l'encrassement et le débit d'air du condenseur.")

        elif etat_bp == "Élevée" and etat_hp != "Élevée":
            famille_panne = "Famille 5 : Compresseur trop petit"
            alertes.append("BP élevée avec HP normale ou faible.")
            recs.append("Contrôler l'étanchéité du compresseur (clapets, joint de culasse, vanne 4 voies).")

        elif etat_bp == "Faible":
            if surchauffe > (8.0 + tol):
                if sous_refroidissement < (4.0 - tol):
                    famille_panne = "Famille 2 : Manque de charge"
                    alertes.append(f"BP faible, grande surchauffe ({surchauffe} K), S/R faible ({sous_refroidissement} K).")
                    recs.append("Rechercher et réparer la fuite (bulles au voyant), puis compléter la charge.")
                elif params["dt_ligne_liq"]:
                    famille_panne = "Famille 3 : Pré-détente"
                    alertes.append(f"BP faible, grande surchauffe ({surchauffe} K), Δθ anormal ligne liquide.")
                    recs.append("Vérifier le filtre déshydrateur (colmaté), vanne partiellement fermée ou pincement.")
                else:
                    famille_panne = "Famille 1 : Détendeur trop petit"
                    alertes.append(f"BP faible, grande surchauffe ({surchauffe} K), bon S/R ({sous_refroidissement} K).")
                    recs.append("Vérifier le réglage de la surchauffe, le diamètre de l'orifice ou le bulbe.")
            else:
                famille_panne = "Famille 4 : Évaporateur trop petit"
                if params["dt_air_evap_etat"] == "Faible":
                    alertes.append(f"BP faible, SH normale/faible ({surchauffe} K), Δθ air faible (évaporateur encrassé/givré).")
                    recs.append("Nettoyer / dégivrer l'évaporateur.")
                elif params["dt_air_evap_etat"] == "Grand":
                    alertes.append(f"BP faible, SH normale/faible ({surchauffe} K), Δθ air grand (manque de débit d'air).")
                    recs.append("Vérifier le ventilateur d'évaporateur et la circulation d'air.")
                else:
                    alertes.append(f"BP faible, surchauffe normale ou faible ({surchauffe} K).")
                    recs.append("Contrôler le givrage, l'encrassement et le débit d'air de l'évaporateur.")

        # 3. Contrôles complémentaires sur les plages normales (avec tolérance)
        if surchauffe > (8.0 + tol) and not famille_panne:
            alertes.append(f"Surchauffe élevée ({surchauffe} K)")
            recs.append("Manque de liquide à l'évaporateur : vérifier charge et détendeur.")
        elif surchauffe < (5.0 - tol) and not famille_panne:
            alertes.append(f"Surchauffe faible ({surchauffe} K) - risque coup de liquide")
            recs.append("Contrôler le bulbe et le réglage du détendeur.")

        if sous_refroidissement < (4.0 - tol) and not famille_panne:
            alertes.append(f"Sous-refroidissement faible ({sous_refroidissement} K)")
            recs.append("Manque de liquide au condenseur : vérifier une éventuelle fuite.")
        elif sous_refroidissement > (7.0 + tol) and not famille_panne:
            alertes.append(f"Sous-refroidissement élevé ({sous_refroidissement} K)")
            recs.append("Excès possible de fluide frigorigène.")

        if delta_t_evap > (12.0 + tol_cond) and not famille_panne:
            alertes.append(f"ΔT évaporateur élevé ({delta_t_evap} K)")
            recs.append("Vérifier le givrage et la ventilation de l'évaporateur.")

        if params["t_ref"] > 105:
            alertes.append("T° refoulement excessive (> 105 °C)")
            recs.append("Vérifier la surchauffe et les clapets du compresseur.")

        if params["use_elec"] and params["intensite_a"] and params["intensite_a"] > 12.0:
            alertes.append("Surcharge électrique compresseur")
            recs.append("Contrôler l'intensité et la tension réseau.")

    diagnostic = f"{famille_panne} — " + " | ".join(alertes) if famille_panne else ("Fonctionnement normal" if not alertes else " | ".join(alertes))
    recommandation = f"Tous les paramètres sont dans les plages normales (SH : 5-8 K, S/R : 4-7 K, tol. ±{tol} K)." if not recs else " | ".join(recs)

    return {
        **params,
        "t_evap_sat": t_evap_sat,
        "t_cond_sat": t_cond_sat,
        "surchauffe": surchauffe,
        "sous_refroidissement": sous_refroidissement,
        "delta_t_cond": delta_t_cond,
        "delta_t_evap": delta_t_evap,
        "delta_t_air_evap": delta_t_air_evap,
        "taux_compression": taux_compression,
        "etat_bp_auto": etat_bp,
        "etat_hp_auto": etat_hp,
        "erreurs_physiques": erreurs_physiques,
        "avertissements_physiques": avertissements_physiques,
        "diagnostic_thermo": diagnostic,
        "recommandation": recommandation,
        "est_normal": len(alertes) == 0,
        "heure_calcul": datetime.now().strftime("%d/%m/%Y - %H:%M")
    }

# ==============================================================================
# 6. COMPOSANTS VISUELS (Jauges semi-circulaires + Schéma SVG du circuit)
# ==============================================================================
def make_gauge(title, value, max_val, color, is_ok):
    badge_color = "#10b981" if is_ok else "#f43f5e"
    badge_txt = "✓ OK" if is_ok else "⚠ ALERTE"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": " K", "font": {"size": 22, "color": "#ffffff"}},
        title={"text": f"<b>{title}</b>", "font": {"size": 13, "color": "#cbd5e1"}},
        gauge={
            "axis": {"range": [0, max_val], "visible": False},
            "bar": {"color": color, "thickness": 0.35},
            "bgcolor": "#1e3a5f",
            "borderwidth": 0,
        }
    ))
    fig.add_annotation(
        x=0.5, y=-0.20,
        text=f"<b style='color:{badge_color}'>{badge_txt}</b>",
        showarrow=False,
        font={"size": 12}
    )
    fig.update_layout(
        height=180,
        margin=dict(l=8, r=8, t=38, b=36),
        paper_bgcolor="#112240",
        font={"color": "#ffffff"}
    )
    return fig

def render_circuit_svg(res):
    return (
        '<div class="card">'
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;flex-wrap:wrap;gap:6px;">'
        '<span style="font-size:15px;font-weight:600;color:#e2e8f0;">🔵 Schéma du circuit</span>'
        '<span style="font-size:12px;color:#cbd5e1;"><span style="color:#f43f5e;">●</span> HP &nbsp;&nbsp;<span style="color:#14b8a6;">●</span> BP</span>'
        '</div>'
        '<svg viewBox="0 0 680 300" style="width:100%;height:auto;display:block;">'
        '<path d="M 520 140 L 520 65 L 110 65 L 110 125" fill="none" stroke="#f43f5e" stroke-width="4" stroke-linejoin="round"/>'
        '<path d="M 110 165 L 110 230 L 520 230 L 520 190" fill="none" stroke="#14b8a6" stroke-width="4" stroke-linejoin="round"/>'
        '<rect x="235" y="32" width="170" height="66" rx="12" fill="#3a1c2e" stroke="#f43f5e" stroke-width="2.5"/>'
        '<text x="320" y="60" text-anchor="middle" fill="#fda4af" font-size="14" font-weight="bold">Condenseur</text>'
        f'<text x="320" y="82" text-anchor="middle" fill="#ffffff" font-size="13">{res["p_hp_bar"]} bar / {res["t_cond_sat"]} °C</text>'
        '<rect x="235" y="198" width="170" height="66" rx="12" fill="#10363a" stroke="#14b8a6" stroke-width="2.5"/>'
        '<text x="320" y="226" text-anchor="middle" fill="#5eead4" font-size="14" font-weight="bold">Évaporateur</text>'
        f'<text x="320" y="248" text-anchor="middle" fill="#ffffff" font-size="13">{res["p_bp_bar"]} bar / {res["t_evap_sat"]} °C</text>'
        '<polygon points="94,125 126,125 110,145" fill="#112240" stroke="#ffffff" stroke-width="2"/>'
        '<polygon points="94,165 126,165 110,145" fill="#112240" stroke="#ffffff" stroke-width="2"/>'
        '<text x="142" y="150" fill="#e2e8f0" font-size="13">Détendeur</text>'
        '<circle cx="520" cy="160" r="34" fill="#112240" stroke="#e2e8f0" stroke-width="2.5"/>'
        '<line x1="505" y1="185" x2="515" y2="132" stroke="#e2e8f0" stroke-width="2"/>'
        '<line x1="535" y1="185" x2="525" y2="132" stroke="#e2e8f0" stroke-width="2"/>'
        '<text x="475" y="156" text-anchor="end" fill="#e2e8f0" font-size="13" font-weight="bold">Compresseur</text>'
        f'<text x="475" y="174" text-anchor="end" fill="#94a3b8" font-size="12">Taux {res["taux_compression"]}</text>'
        '<text x="175" y="34" text-anchor="middle" fill="#cbd5e1" font-size="12">Liquide</text>'
        f'<text x="175" y="52" text-anchor="middle" fill="#ffffff" font-size="15" font-weight="bold">{res["t_liq"]} °C</text>'
        '<text x="470" y="34" text-anchor="middle" fill="#cbd5e1" font-size="12">Refoulement</text>'
        f'<text x="470" y="52" text-anchor="middle" fill="#ffffff" font-size="15" font-weight="bold">{res["t_ref"]} °C</text>'
        '<rect x="460" y="218" width="175" height="62" rx="10" fill="#3b2632" stroke="#fda4af" stroke-width="1"/>'
        '<text x="478" y="238" fill="#fecdd3" font-size="12" font-weight="bold">Aspiration</text>'
        f'<text x="478" y="255" fill="#ffffff" font-size="13">{res["t_asp"]} °C</text>'
        f'<text x="478" y="271" fill="#e2e8f0" font-size="12">SH {res["surchauffe"]} K</text>'
        '</svg>'
        '</div>'
    )

# ==============================================================================
# 7. INITIALISATION DES PARAMÈTRES DE SESSION
# ==============================================================================
if "params" not in st.session_state:
    st.session_state["params"] = {
        "type_installation": "Froid commercial positif",
        "mode_bp_hp": "Automatique",
        "etat_bp_manuel": "Normale",
        "etat_hp_manuel": "Normale/Faible",
        "tol_capteur": 0.5,
        "tol_cond": 1.0,
        "fluide": "R134a",
        "p_bp_bar": 1.6, "p_hp_bar": 9.2,
        "t_asp": 2.0, "t_liq": 35.0,
        "t_amb": 26.0, "t_local": 2.0, "t_ref": 75.0,
        "dt_ligne_liq": False, "test_incondensables": "Négatif",
        "dt_air_evap_etat": "Normal", "dt_air_cond": "Normal",
        "use_elec": False, "intensite_a": 6.5, "tension_v": 230.0,
        "use_evap": False, "t_soufflage": -2.0, "humidite_rel": 75,
        "use_etats": False, "etat_comp": "Marche", "etat_degiv": "Inactif", "etat_secu": "OK (Normales)"
    }

if "resultat_diag" not in st.session_state:
    st.session_state["resultat_diag"] = executer_diagnostic(st.session_state["params"])
res = st.session_state["resultat_diag"]
top_ia = predire_panne_ia(res)

# ==============================================================================
# 8. EN-TÊTE COMPACT & NAVIGATION PAR ONGLETS
# ==============================================================================
st.markdown(
    f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;'>"
    f"<div><h2 style='margin:0;'>❄️ Supervision Frigorifique & IA</h2>"
    f"<span style='color:#94a3b8;font-size:13px;'><b>{res['type_installation']}</b> • Fluide : <b>{res['fluide']}</b> • Tolérance : ±{res['tol_capteur']} °C • Dernier calcul : {res['heure_calcul']}</span></div>"
    f"<div class='card' style='margin:0;padding:6px 14px;font-size:13px;'>🌡️ Ext. <b>{res['t_amb']} °C</b></div>"
    f"</div>",
    unsafe_allow_html=True
)

tab_accueil, tab_params, tab_hist = st.tabs([
    "🏠 Tableau de bord",
    "⚙️ Saisie & Paramètres",
    "🕒 Historique & Évolution"
])

# --- ONGLET 1 : TABLEAU DE BORD ---
with tab_accueil:
    # Alertes de cohérence physique prioritaires
    if res["erreurs_physiques"]:
        for err in res["erreurs_physiques"]:
            st.error(f"🚫 {err}")
    if res["avertissements_physiques"]:
        for av in res["avertissements_physiques"]:
            st.warning(f"⚠️ {av}")

    col_main, col_side = st.columns([2.2, 1.1])

    with col_main:
        st.markdown(render_circuit_svg(res), unsafe_allow_html=True)

    with col_side:
        if res["est_normal"]:
            st.markdown(
                f"<div class='status-ok'>"
                f"<h4 style='margin:0;color:#ffffff;'>✅ Fonctionnement normal</h4>"
                f"<p style='margin:4px 0 0 0;color:#cbd5e1;font-size:13px;'>{res['recommandation']}</p>"
                f"</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div class='status-alert'>"
                f"<h4 style='margin:0;color:#fda4af;'>⚠️ Diagnostic : Alerte détectée</h4>"
                f"<p style='margin:4px 0 4px 0;color:#ffe4e6;font-size:13px;'><b>{res['diagnostic_thermo']}</b></p>"
                f"<p style='margin:0;color:#cbd5e1;font-size:12px;'>👉 {res['recommandation']}</p>"
                f"</div>",
                unsafe_allow_html=True
            )

        tol = res["tol_capteur"]
        tol_cond = res["tol_cond"]
        sh_ok = (5.0 - tol) <= res["surchauffe"] <= (8.0 + tol)
        sr_ok = (4.0 - tol) <= res["sous_refroidissement"] <= (7.0 + tol)
        dtc_ok = res["delta_t_cond"] <= (15.0 + tol_cond)
        dte_ok = res["delta_t_evap"] <= (12.0 + tol_cond)
        bp_ok = res["etat_bp_auto"] == "Normale"
        hp_ok = res["etat_hp_auto"] != "Élevée"

        # Détails des mesures
        st.markdown(f"""
        <div class="card">
          <div style="font-weight:600;margin-bottom:8px;">📊 Détails des mesures ({res['mode_bp_hp']})</div>
          <div class="metric-row"><span>État BP ({res['t_evap_sat']} °C)</span><span><b>{res['etat_bp_auto']}</b> &nbsp;<span class="{'badge-ok' if bp_ok else 'badge-alert'}">{'OK' if bp_ok else 'ALT'}</span></span></div>
          <div class="metric-row"><span>État HP ({res['t_cond_sat']} °C)</span><span><b>{res['etat_hp_auto']}</b> &nbsp;<span class="{'badge-ok' if hp_ok else 'badge-alert'}">{'OK' if hp_ok else 'ALT'}</span></span></div>
          <div class="metric-row"><span>Surchauffe (5 à 8 K)</span><span><b>{res['surchauffe']} K</b> &nbsp;<span class="{'badge-ok' if sh_ok else 'badge-alert'}">{'OK' if sh_ok else 'ALT'}</span></span></div>
          <div class="metric-row"><span>Sous-refroid. (4 à 7 K)</span><span><b>{res['sous_refroidissement']} K</b> &nbsp;<span class="{'badge-ok' if sr_ok else 'badge-alert'}">{'OK' if sr_ok else 'ALT'}</span></span></div>
          <div class="metric-row"><span>ΔT condenseur (≤ {15.0 + tol_cond} K)</span><span><b>{res['delta_t_cond']} K</b> &nbsp;<span class="{'badge-ok' if dtc_ok else 'badge-alert'}">{'OK' if dtc_ok else 'ALT'}</span></span></div>
          <div class="metric-row"><span>ΔT évaporateur (≤ {12.0 + tol_cond} K)</span><span><b>{res['delta_t_evap']} K</b> &nbsp;<span class="{'badge-ok' if dte_ok else 'badge-alert'}">{'OK' if dte_ok else 'ALT'}</span></span></div>
        </div>
        """, unsafe_allow_html=True)

        # Carte IA intégrée proprement (tout reste dans le même bloc card)
        ia_html = "<div class='card'><div style='font-weight:600;margin-bottom:8px;'>🤖 Prédiction IA (RandomForest)</div>"
        for nom_classe, pct in top_ia:
            ia_html += (
                f"<div style='display:flex;justify-content:space-between;font-size:13px;'>"
                f"<span>{nom_classe}</span><b>{pct} %</b></div>"
                f"<div class='ia-bar-bg'><div class='ia-bar-fill' style='width:{min(max(pct, 0), 100)}%;'></div></div>"
            )
        ia_html += "</div>"
        st.markdown(ia_html, unsafe_allow_html=True)

        if st.button("💾 Enregistrer ce relevé (SQLite / CSV)", type="primary", use_container_width=True, disabled=len(res["erreurs_physiques"]) > 0):
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("""
                INSERT INTO releves (
                    date_heure, type_installation, fluide, p_bp_bar, p_hp_bar, t_evap_sat, t_asp, surchauffe,
                    t_cond_sat, t_liq, sous_refroidissement, t_amb, t_local, t_refoulement,
                    t_soufflage, humidite_rel, intensite_a, tension_v,
                    etat_compresseur, etat_degivrage, etat_securites,
                    delta_t_cond, delta_t_evap, delta_t_air_evap,
                    etat_bp_auto, etat_hp_auto,
                    diagnostic_thermo, prediction_ia, recommandation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                res["type_installation"], res["fluide"], res["p_bp_bar"], res["p_hp_bar"],
                res["t_evap_sat"], res["t_asp"], res["surchauffe"],
                res["t_cond_sat"], res["t_liq"], res["sous_refroidissement"],
                res["t_amb"], res["t_local"], res["t_ref"],
                res["t_soufflage"], res["humidite_rel"], res["intensite_a"], res["tension_v"],
                res["etat_comp"], res["etat_degiv"], res["etat_secu"],
                res["delta_t_cond"], res["delta_t_evap"], res["delta_t_air_evap"],
                res["etat_bp_auto"], res["etat_hp_auto"],
                res["diagnostic_thermo"], f"{top_ia[0][0]} ({top_ia[0][1]} %)", res["recommandation"]
            ))
            conn.commit()
            df_export = pd.read_sql_query("SELECT * FROM releves ORDER BY id DESC", conn)
            conn.close()
            df_export.to_csv(CSV_FILE, sep=";", index=False, encoding="utf-8-sig")
            st.toast("Relevé sauvegardé et donnees_powerbi.csv mis à jour !", icon="✅")

    # Ligne inférieure : 4 Jauges + Profil de températures du cycle
    bot_l, bot_r = st.columns([1.6, 1.4])
    with bot_l:
        st.markdown("#### ⏱️ Indicateurs clés")
        g1, g2 = st.columns(2)
        g1.plotly_chart(make_gauge("Surchauffe", res["surchauffe"], 20, "#38bdf8", sh_ok), use_container_width=True)
        g2.plotly_chart(make_gauge("Sous-refroid.", res["sous_refroidissement"], 15, "#2dd4bf", sr_ok), use_container_width=True)
        g3, g4 = st.columns(2)
        g3.plotly_chart(make_gauge("ΔT Condenseur", res["delta_t_cond"], 25, "#fb923c", dtc_ok), use_container_width=True)
        g4.plotly_chart(make_gauge("ΔT Évaporateur", res["delta_t_evap"], 20, "#a78bfa", dte_ok), use_container_width=True)

    with bot_r:
        st.markdown("#### 🌡️ Profil de températures du cycle")
        labels = ["Évap.", "Local", "Aspir.", "Amb.", "Liquide", "Cond.", "Refoul."]
        vals = [res["t_evap_sat"], res["t_local"], res["t_asp"], res["t_amb"], res["t_liq"], res["t_cond_sat"], res["t_ref"]]
        colors = ["#14b8a6", "#38bdf8", "#0ea5e9", "#94a3b8", "#fb923c", "#f97316", "#f43f5e"]

        fig_bar = go.Figure(data=[
            go.Bar(x=labels, y=vals, marker_color=colors, text=[f"{v}°C" for v in vals], textposition="outside")
        ])
        fig_bar.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=25, b=10),
            paper_bgcolor="#112240",
            plot_bgcolor="#112240",
            font={"color": "#cbd5e1"},
            yaxis_title="°C"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# --- ONGLET 2 : SAISIE & PARAMÈTRES ---
with tab_params:
    st.subheader("Saisie des mesures de l'installation")
    p = st.session_state["params"]
    liste_fluides = ["R134a", "R22", "R404A", "R410A", "R32", "R290", "R407C"]
    liste_types = list(PLAGES_EVAP.keys())

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 1. Type d'installation & mesures de base")
        type_installation = st.selectbox(
            "Type d'installation",
            liste_types,
            index=liste_types.index(p["type_installation"]) if p["type_installation"] in liste_types else 1,
        )
        fluide = st.selectbox("Fluide frigorigène", liste_fluides, index=liste_fluides.index(p["fluide"]) if p["fluide"] in liste_fluides else 0)
        p_bp_bar = st.number_input("Pression BP relative (bar)", min_value=-0.5, max_value=20.0, value=float(p["p_bp_bar"]), step=0.1)
        p_hp_bar = st.number_input("Pression HP relative (bar)", min_value=1.0, max_value=45.0, value=float(p["p_hp_bar"]), step=0.1)
        t_asp = st.number_input("Température d'aspiration / bulbe (°C)", value=float(p["t_asp"]), step=0.5)
        t_liq = st.number_input("Température ligne liquide (°C)", value=float(p["t_liq"]), step=0.5)
        t_amb = st.number_input("Température ambiante ext. (°C)", value=float(p["t_amb"]), step=0.5)
        t_local = st.number_input("Température local / chambre froide (°C)", value=float(p["t_local"]), step=0.5)
        t_ref = st.number_input("Température de refoulement (°C)", value=float(p["t_ref"]), step=1.0)

    with c_right:
        st.markdown("#### 2. Critères de diagnostic & tolérances capteurs")
        mode_bp_hp = st.radio("Évaluation BP / HP", ["Automatique", "Manuel"], index=0 if p["mode_bp_hp"] == "Automatique" else 1, horizontal=True)
        if mode_bp_hp == "Manuel":
            etat_bp_manuel = st.selectbox("État forcé de la BP", ["Normale", "Faible", "Élevée"], index=["Normale", "Faible", "Élevée"].index(p["etat_bp_manuel"]))
            etat_hp_manuel = st.selectbox("État forcé de la HP", ["Normale/Faible", "Élevée"], index=["Normale/Faible", "Élevée"].index(p["etat_hp_manuel"]))
        else:
            etat_bp_manuel, etat_hp_manuel = p["etat_bp_manuel"], p["etat_hp_manuel"]
            t_min, t_max = PLAGES_EVAP[type_installation]
            st.caption(f"Plage normale d'évaporation pour **{type_installation}** : **{t_min} °C à {t_max} °C**.")

        tol_capteur = st.slider("Tolérance capteurs BP / SH / S/R (± °C / K)", 0.0, 1.5, float(p["tol_capteur"]), 0.1)
        tol_cond = st.slider("Tolérance ΔT condenseur / évap (+ K)", 0.0, 3.0, float(p["tol_cond"]), 0.5)
        dt_ligne_liq = st.checkbox("Présence d'un Δθ anormal sur la ligne liquide (ex: déshydrateur colmaté)", value=p["dt_ligne_liq"])
        test_incondensables = st.radio("Test des incondensables", ["Négatif", "Positif"], index=0 if p["test_incondensables"] == "Négatif" else 1, horizontal=True)
        dt_air_evap_etat = st.selectbox("Δθ air sur l'évaporateur", ["Normal", "Faible", "Grand"], index=["Normal", "Faible", "Grand"].index(p["dt_air_evap_etat"]))
        dt_air_cond = st.selectbox("Δθ air sur le condenseur", ["Normal", "Faible", "Grand"], index=["Normal", "Faible", "Grand"].index(p["dt_air_cond"]))

        st.markdown("#### 3. Entrées complémentaires (optionnel)")
        use_elec = st.checkbox("Ajouter mesures électriques (I, U)", value=p["use_elec"])
        if use_elec:
            intensite_a = st.number_input("Intensité compresseur (A)", value=float(p["intensite_a"] or 6.5), step=0.1)
            tension_v = st.number_input("Tension d'alimentation (V)", value=float(p["tension_v"] or 230.0), step=1.0)
        else:
            intensite_a, tension_v = None, None

        use_evap = st.checkbox("Ajouter mesures évaporateur (T_souff, HR)", value=p["use_evap"])
        if use_evap:
            t_soufflage = st.number_input("Température soufflage d'air (°C)", value=float(p["t_soufflage"] or -2.0), step=0.5)
            humidite_rel = st.slider("Humidité relative (%)", 0, 100, int(p["humidite_rel"] or 75))
        else:
            t_soufflage, humidite_rel = None, None

        use_etats = st.checkbox("Ajouter états logiques (Comp., Dégiv., Sécu.)", value=p["use_etats"])
        if use_etats:
            etat_comp = st.radio("État compresseur", ["Marche", "Arrêt"], horizontal=True)
            etat_degiv = st.radio("État dégivrage", ["Inactif", "Actif"], horizontal=True)
            etat_secu = st.selectbox("État des sécurités", ["OK (Normales)", "Pressostat HP déclenché", "Pressostat BP déclenché", "Relais thermique déclenché"])
        else:
            etat_comp, etat_degiv, etat_secu = None, None, None

    if st.button("🔍 Lancer / Relancer le diagnostic (Expert + IA)", type="primary", use_container_width=True):
        new_params = {
            "type_installation": type_installation,
            "mode_bp_hp": mode_bp_hp,
            "etat_bp_manuel": etat_bp_manuel,
            "etat_hp_manuel": etat_hp_manuel,
            "tol_capteur": tol_capteur,
            "tol_cond": tol_cond,
            "fluide": fluide, "p_bp_bar": p_bp_bar, "p_hp_bar": p_hp_bar,
            "t_asp": t_asp, "t_liq": t_liq, "t_amb": t_amb, "t_local": t_local, "t_ref": t_ref,
            "dt_ligne_liq": dt_ligne_liq, "test_incondensables": test_incondensables,
            "dt_air_evap_etat": dt_air_evap_etat, "dt_air_cond": dt_air_cond,
            "use_elec": use_elec, "intensite_a": intensite_a, "tension_v": tension_v,
            "use_evap": use_evap, "t_soufflage": t_soufflage, "humidite_rel": humidite_rel,
            "use_etats": use_etats, "etat_comp": etat_comp, "etat_degiv": etat_degiv, "etat_secu": etat_secu,
        }
        st.session_state["params"] = new_params
        st.session_state["resultat_diag"] = executer_diagnostic(new_params)
        st.success("Diagnostic mis à jour ! Revenez sur l'onglet **🏠 Tableau de bord** pour voir le résultat.")

# --- ONGLET 3 : HISTORIQUE & ÉVOLUTION ---
with tab_hist:
    st.subheader("Historique des relevés enregistrés")
    conn = sqlite3.connect(DB_FILE)
    df_hist = pd.read_sql_query("SELECT * FROM releves ORDER BY id DESC", conn)
    conn.close()

    if not df_hist.empty:
        if len(df_hist) >= 2:
            st.markdown("#### 📈 Comparaison de vos relevés enregistrés")
            df_plot = df_hist.sort_values("id")
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=df_plot["date_heure"], y=df_plot["t_refoulement"], name="Refoulement", line=dict(color="#f43f5e", width=2)))
            fig_h.add_trace(go.Scatter(x=df_plot["date_heure"], y=df_plot["t_cond_sat"], name="Condensation", line=dict(color="#fb923c", width=2)))
            fig_h.add_trace(go.Scatter(x=df_plot["date_heure"], y=df_plot["t_asp"], name="Aspiration", line=dict(color="#38bdf8", width=2)))
            fig_h.add_trace(go.Scatter(x=df_plot["date_heure"], y=df_plot["t_evap_sat"], name="Évaporation", line=dict(color="#14b8a6", width=2)))
            fig_h.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="#112240",
                plot_bgcolor="#112240",
                font={"color": "#cbd5e1"},
                legend=dict(orientation="h", y=-0.25)
            )
            st.plotly_chart(fig_h, use_container_width=True)

        st.dataframe(df_hist, use_container_width=True)
    else:
        st.info("Aucun relevé enregistré pour le moment. Utilisez le bouton **Enregistrer ce relevé** dans l'onglet Tableau de bord.")