import streamlit as st
import os
import numpy as np
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from tensorflow import keras
from scipy import stats
import pywt
import tempfile
import io
import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, HRFlowable, PageBreak, Image as RLImage)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch, cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics import renderPDF

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Lung Sound Classifier Pro",
    page_icon="🫁",
    layout="wide"
)

# ─── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main {padding-top: 1.5rem;}
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #1a73e8, #0d47a1);
        color: white;
        padding: 0.75rem;
        font-size: 1.1rem;
        border-radius: 10px;
        border: none;
        margin-top: 0.5rem;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(26,115,232,0.4);
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 14px;
        margin: 1rem 0;
        text-align: center;
    }
    .card-normal  {background:#d4edda; border:2px solid #28a745;}
    .card-warning {background:#fff3cd; border:2px solid #ffc107;}
    .card-danger  {background:#f8d7da; border:2px solid #dc3545;}
    .card-severe  {background:#f5c6cb; border:3px solid #721c24;}
    .risk-bar-container {
        background: #e9ecef;
        border-radius: 20px;
        height: 22px;
        margin: 6px 0;
        overflow: hidden;
    }
    .risk-bar {
        height: 100%;
        border-radius: 20px;
        transition: width 0.6s ease;
    }
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #1a1a2e;
        border-bottom: 2px solid #1a73e8;
        padding-bottom: 4px;
        margin: 1.2rem 0 0.6rem;
    }
    .rec-card {
        background: #f0f4ff;
        border-left: 4px solid #1a73e8;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.95rem;
    }
    .rec-urgent {
        background: #fff0f0;
        border-left: 4px solid #dc3545;
    }
    .metric-box {
        background: white;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)


# ─── Risk Score Engine ───────────────────────────────────────────────────────
RISK_CONFIG = {
    'Normal': {
        'base_risk': 5,
        'color': '#28a745',
        'level': 'Low',
        'emoji': '✅',
        'card': 'card-normal'
    },
    'Asthma': {
        'base_risk': 55,
        'color': '#ffc107',
        'level': 'Moderate',
        'emoji': '⚠️',
        'card': 'card-warning'
    },
    'COPD': {
        'base_risk': 72,
        'color': '#fd7e14',
        'level': 'High',
        'emoji': '🔶',
        'card': 'card-danger'
    },
    'Pneumonia': {
        'base_risk': 85,
        'color': '#dc3545',
        'level': 'Critical',
        'emoji': '🔴',
        'card': 'card-severe'
    }
}

def compute_risk_score(predicted_class, confidence, probabilities):
    """Compute composite risk score (0–100) from prediction + probabilities."""
    cfg = RISK_CONFIG[predicted_class]
    base = cfg['base_risk']

    # Adjust by confidence: high confidence → closer to base
    conf_factor = 0.6 + 0.4 * confidence
    score = base * conf_factor

    # Entropy penalty: high uncertainty → +risk
    probs = np.array(list(probabilities.values()), dtype=float)
    entropy = -np.sum(probs * np.log(probs + 1e-10)) / np.log(len(probs))
    score += entropy * 8

    # Dangerous class weight: if any dangerous class has notable prob → +risk
    danger_weight = probabilities.get('Pneumonia', 0) * 20 + probabilities.get('COPD', 0) * 10
    score += danger_weight

    return float(np.clip(score, 0, 100))


def risk_level_label(score):
    if score < 20:   return "Low",      "#28a745"
    if score < 45:   return "Moderate", "#ffc107"
    if score < 70:   return "High",     "#fd7e14"
    return               "Critical",   "#dc3545"


# ─── Recommendation Engine ───────────────────────────────────────────────────
RECOMMENDATIONS = {
    'Normal': {
        'immediate': [],
        'lifestyle': [
            "Maintain regular aerobic exercise (30 min, 5×/week) to keep lungs healthy.",
            "Avoid smoking and second-hand smoke exposure.",
            "Stay up to date with flu and pneumococcal vaccinations.",
            "Monitor air quality index (AQI) and limit outdoor activity on high-pollution days.",
        ],
        'followup': [
            "Routine check-up every 12 months is sufficient.",
            "Repeat lung sound screening annually or if symptoms develop.",
        ],
        'monitoring': [
            "Watch for new symptoms: persistent cough, wheezing, or shortness of breath.",
        ]
    },
    'Asthma': {
        'immediate': [
            "Ensure rescue inhaler (SABA) is available and not expired.",
            "Identify and avoid known triggers (allergens, cold air, exercise).",
        ],
        'lifestyle': [
            "Keep an asthma action plan updated with your physician.",
            "Use air purifiers (HEPA) indoors; maintain humidity 40–50%.",
            "Practice breathing exercises (Buteyko or pursed-lip breathing).",
            "Avoid NSAIDs/aspirin if aspirin-exacerbated respiratory disease is suspected.",
            "Maintain a healthy weight — obesity worsens asthma control.",
        ],
        'followup': [
            "Schedule a pulmonologist visit within 2–4 weeks.",
            "Spirometry (PFT) recommended to confirm diagnosis and severity.",
            "FeNO (fractional exhaled nitric oxide) test to assess eosinophilic inflammation.",
        ],
        'monitoring': [
            "Track peak expiratory flow (PEF) daily using a peak flow meter.",
            "Log symptom frequency; seek care if nighttime symptoms occur >2×/month.",
            "Review and adjust controller therapy every 3–6 months.",
        ]
    },
    'COPD': {
        'immediate': [
            "Seek physician evaluation promptly — COPD requires confirmed spirometry diagnosis.",
            "If currently smoking, enroll in a smoking cessation program immediately.",
        ],
        'lifestyle': [
            "Enroll in a pulmonary rehabilitation program (improves exercise tolerance significantly).",
            "Adopt a high-protein, high-calorie diet if underweight (malnutrition is common).",
            "Use supplemental oxygen if prescribed (SpO2 < 88% at rest).",
            "Annual influenza vaccine and pneumococcal vaccine are strongly recommended.",
            "Avoid exposure to dust, fumes, and biomass smoke.",
        ],
        'followup': [
            "Pulmonologist referral within 1–2 weeks.",
            "Spirometry (post-bronchodilator FEV1/FVC) essential for GOLD staging.",
            "6-Minute Walk Test (6MWT) to assess functional capacity.",
            "CT chest to rule out emphysema pattern and lung cancer.",
        ],
        'monitoring': [
            "Monitor SpO2 daily with a pulse oximeter.",
            "Track exacerbation frequency — >2/year indicates high-risk group.",
            "Reassess every 3 months during initial management.",
            "CAT (COPD Assessment Test) or mMRC Dyspnea Scale at each visit.",
        ]
    },
    'Pneumonia': {
        'immediate': [
            "⚠️ URGENT: Seek immediate medical attention / Emergency Room visit.",
            "Do not delay — bacterial pneumonia can deteriorate rapidly.",
            "If SpO2 < 94%, O2 supplementation is required urgently.",
            "Avoid self-medicating; antibiotics require culture-guided prescription.",
        ],
        'lifestyle': [
            "Complete bed rest and adequate hydration (2–3 L fluids/day unless restricted).",
            "Avoid smoking and alcohol which impair immune response.",
            "Use incentive spirometry or deep breathing exercises post-treatment.",
        ],
        'followup': [
            "ER or urgent care visit today — do not wait.",
            "Chest X-ray (PA + Lateral) and blood cultures before antibiotics.",
            "CBC, CRP, Procalcitonin, and ABG (if hypoxic) needed.",
            "PSI/PORT score or CURB-65 to guide inpatient vs outpatient decision.",
            "Follow-up chest X-ray at 6–8 weeks to confirm resolution.",
        ],
        'monitoring': [
            "Monitor temperature, RR, HR, and SpO2 every 4–6 hours.",
            "Watch for red flags: confusion, RR > 30, BP < 90/60, SpO2 < 90%.",
            "Reassess clinical response at 48–72 hours of antibiotic therapy.",
        ]
    }
}


def get_recommendations(predicted_class, risk_score, confidence):
    recs = RECOMMENDATIONS[predicted_class]
    extra = []
    if confidence < 0.6:
        extra.append("Model confidence is low (<60%). Repeat recording in a quiet environment or consult a clinician for auscultation.")
    if risk_score > 75 and predicted_class != 'Pneumonia':
        extra.append("Risk score is elevated. Consider additional diagnostic workup even if primary diagnosis seems stable.")
    return recs, extra


# ─── PDF Report Generator ─────────────────────────────────────────────────────
def generate_pdf_report(result, risk_score, patient_info, fig_bytes_proba, fig_bytes_wave):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle('ReportTitle',
        parent=styles['Title'],
        fontSize=20, textColor=colors.HexColor('#0d47a1'),
        spaceAfter=4, alignment=TA_CENTER)

    subtitle_style = ParagraphStyle('Subtitle',
        parent=styles['Normal'],
        fontSize=10, textColor=colors.HexColor('#555555'),
        spaceAfter=2, alignment=TA_CENTER)

    section_style = ParagraphStyle('SectionHead',
        parent=styles['Heading2'],
        fontSize=12, textColor=colors.HexColor('#0d47a1'),
        spaceBefore=12, spaceAfter=4,
        borderPad=4)

    body_style = ParagraphStyle('Body',
        parent=styles['Normal'],
        fontSize=9.5, leading=14, spaceAfter=4, alignment=TA_JUSTIFY)

    bullet_style = ParagraphStyle('Bullet',
        parent=styles['Normal'],
        fontSize=9.5, leading=14, leftIndent=14, spaceAfter=3)

    disclaimer_style = ParagraphStyle('Disclaimer',
        parent=styles['Normal'],
        fontSize=8, textColor=colors.HexColor('#888888'),
        alignment=TA_CENTER, spaceBefore=8)

    story = []

    # ── Header ──────────────────────────────────────────────────────────────
    story.append(Paragraph("Lung Sound Analysis Report", title_style))
    story.append(Paragraph("AI-Assisted Pulmonary Screening Tool — For Clinical Reference Only", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#0d47a1'), spaceAfter=8))

    # ── Report Metadata ──────────────────────────────────────────────────────
    now = datetime.datetime.now()
    meta_data = [
        ["Report ID:", f"LSC-{now.strftime('%Y%m%d%H%M%S')}",
         "Generated:", now.strftime("%d %b %Y, %H:%M")],
        ["Patient Name:", patient_info.get('name', 'N/A'),
         "Age / Gender:", f"{patient_info.get('age','N/A')} / {patient_info.get('gender','N/A')}"],
        ["Patient ID:", patient_info.get('pid', 'N/A'),
         "Clinician:", patient_info.get('clinician', 'N/A')],
    ]
    meta_table = Table(meta_data, colWidths=[3.2*cm, 6.5*cm, 3.2*cm, 4.5*cm])
    meta_table.setStyle(TableStyle([
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTNAME', (2,0), (2,-1), 'Helvetica-Bold'),
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f0f4ff')),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.HexColor('#f0f4ff'), colors.HexColor('#e8eeff')]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#c0c8e8')),
        ('ROUNDEDCORNERS', [4]),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # ── Primary Diagnosis ────────────────────────────────────────────────────
    story.append(Paragraph("Primary Diagnosis", section_style))

    pred_class = result['class']
    confidence = result['confidence']
    cfg = RISK_CONFIG[pred_class]

    # Color map for diagnosis
    diag_colors = {
        'Normal':    colors.HexColor('#d4edda'),
        'Asthma':    colors.HexColor('#fff3cd'),
        'COPD':      colors.HexColor('#fde8d2'),
        'Pneumonia': colors.HexColor('#f8d7da'),
    }
    diag_border = {
        'Normal':    colors.HexColor('#28a745'),
        'Asthma':    colors.HexColor('#ffc107'),
        'COPD':      colors.HexColor('#fd7e14'),
        'Pneumonia': colors.HexColor('#dc3545'),
    }

    diag_data = [[
        Paragraph(f"<b>Predicted Condition:</b> {pred_class}", body_style),
        Paragraph(f"<b>Confidence:</b> {confidence*100:.1f}%", body_style),
        Paragraph(f"<b>Risk Level:</b> {cfg['level']}", body_style),
    ]]
    diag_table = Table(diag_data, colWidths=[6*cm, 4.5*cm, 4.5*cm])
    diag_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), diag_colors[pred_class]),
        ('BOX', (0,0), (-1,-1), 2, diag_border[pred_class]),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(diag_table)
    story.append(Spacer(1, 8))

    # ── Class Probabilities Table ────────────────────────────────────────────
    story.append(Paragraph("Classification Probabilities", section_style))
    prob_header = [Paragraph(f"<b>{h}</b>", body_style) for h in ["Condition", "Probability (%)", "Likelihood"]]
    prob_rows = [prob_header]
    likelihood_labels = lambda p: "Very High" if p>0.75 else ("High" if p>0.5 else ("Moderate" if p>0.25 else "Low"))
    for cls, prob in result['probabilities'].items():
        prob_rows.append([
            cls,
            f"{prob*100:.1f}%",
            likelihood_labels(prob)
        ])
    prob_table = Table(prob_rows, colWidths=[5*cm, 5*cm, 5*cm])
    prob_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0d47a1')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9.5),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(prob_table)

    # ── Probability Chart ────────────────────────────────────────────────────
    if fig_bytes_proba:
        story.append(Spacer(1, 6))
        img_proba = RLImage(io.BytesIO(fig_bytes_proba), width=14*cm, height=6*cm)
        story.append(img_proba)

    story.append(Spacer(1, 6))

    # ── Risk Assessment ──────────────────────────────────────────────────────
    story.append(Paragraph("Risk Assessment", section_style))
    risk_level, risk_color_hex = risk_level_label(risk_score)
    risk_bar_data = [
        [Paragraph(f"<b>Composite Risk Score: {risk_score:.1f} / 100</b>", body_style)],
        [Paragraph(f"Risk Level: <b>{risk_level}</b>", body_style)],
    ]
    risk_table = Table(risk_bar_data, colWidths=[15*cm])
    risk_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8f9fa')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor(risk_color_hex)),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(risk_table)
    story.append(Spacer(1, 6))

    # Risk sub-scores
    sub_score_data = [
        [Paragraph("<b>Risk Factor</b>", body_style),
         Paragraph("<b>Score</b>", body_style),
         Paragraph("<b>Contribution</b>", body_style)],
        ["Diagnosis severity", f"{RISK_CONFIG[pred_class]['base_risk']}/100", "Primary driver"],
        ["Model confidence", f"{(1-confidence)*30:.1f}/30", "Uncertainty factor"],
        ["Cross-class probability", f"{(1 - result['probabilities'][pred_class])*20:.1f}/20", "Differential risk"],
        ["Composite (weighted)", f"{risk_score:.1f}/100", "Final score"],
    ]
    sub_table = Table(sub_score_data, colWidths=[6*cm, 3.5*cm, 5.5*cm])
    sub_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#495057')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#dee2e6')),
        ('ALIGN', (1,0), (-1,-1), 'CENTER'),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(sub_table)
    story.append(Spacer(1, 4))

    # ── Waveform ─────────────────────────────────────────────────────────────
    if fig_bytes_wave:
        story.append(Paragraph("Audio Waveform", section_style))
        img_wave = RLImage(io.BytesIO(fig_bytes_wave), width=15*cm, height=4*cm)
        story.append(img_wave)
        story.append(Spacer(1, 4))

    # ── Recommendations ───────────────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Clinical Recommendations", section_style))
    recs, extra_notes = get_recommendations(pred_class, risk_score, confidence)

    rec_sections = [
        ("Immediate Actions", recs['immediate'], colors.HexColor('#dc3545')),
        ("Lifestyle & Preventive Measures", recs['lifestyle'], colors.HexColor('#1a73e8')),
        ("Follow-up & Diagnostic Tests", recs['followup'], colors.HexColor('#0d47a1')),
        ("Ongoing Monitoring", recs['monitoring'], colors.HexColor('#28a745')),
    ]

    for section_title, items, accent_color in rec_sections:
        if not items:
            continue
        story.append(Paragraph(f"<b>{section_title}</b>", ParagraphStyle(
            'RecSection', parent=body_style,
            textColor=accent_color, fontSize=10, spaceBefore=8, spaceAfter=3
        )))
        for item in items:
            story.append(Paragraph(f"• {item}", bullet_style))

    if extra_notes:
        story.append(Spacer(1, 6))
        story.append(Paragraph("<b>Additional Notes:</b>", body_style))
        for note in extra_notes:
            story.append(Paragraph(f"• {note}", bullet_style))

    # ── Condition Info Box ────────────────────────────────────────────────────
    story.append(Spacer(1, 8))
    info_texts = {
        'Normal':    "No abnormal respiratory sounds were detected. Lung fields appear clear on auscultatory analysis.",
        'Asthma':    "Asthma is a chronic inflammatory airway disease characterized by variable airflow obstruction, wheezing, and bronchial hyperresponsiveness. Proper controller therapy significantly reduces exacerbations.",
        'COPD':      "COPD (Chronic Obstructive Pulmonary Disease) is a progressive airflow limitation, typically caused by long-term exposure to harmful gases (especially tobacco smoke). Early identification and smoking cessation slow disease progression.",
        'Pneumonia': "Pneumonia is an acute infection of the lung parenchyma causing consolidation, impaired gas exchange, and systemic inflammation. Bacterial pneumonia requires prompt antibiotic therapy. THIS IS A MEDICAL EMERGENCY — seek care immediately."
    }
    info_table = Table([[Paragraph(f"<b>About {pred_class}:</b> {info_texts[pred_class]}", body_style)]],
                       colWidths=[15*cm])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#e8f0fe')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#1a73e8')),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(info_table)

    # ── Footer / Disclaimer ───────────────────────────────────────────────────
    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cccccc')))
    story.append(Paragraph(
        "⚠️ DISCLAIMER: This report is generated by an AI-assisted tool for educational and screening purposes only. "
        "It does NOT constitute a medical diagnosis. Always consult a qualified healthcare professional. "
        "Feature extraction: MFCC, Mel-Spectrogram, Wavelet, FBSE, Spectral features. Model: CNN-LSTM Hybrid.",
        disclaimer_style
    ))
    story.append(Paragraph(
        f"Report generated: {now.strftime('%d %B %Y at %H:%M:%S')} | Lung Sound Classifier Pro v2.0",
        disclaimer_style
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ─── Feature Extractor / Predictor ───────────────────────────────────────────
class LungSoundPredictor:
    def __init__(self, model_path='lung_sound_model_best.keras', scaler_path='scaler.pkl'):
        self.model = None
        self.scaler = None
        self.class_names = ['Normal', 'Asthma', 'COPD', 'Pneumonia']
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.load_model_and_scaler()

    def load_model_and_scaler(self):
        try:
            def weighted_categorical_accuracy(y_true, y_pred):
                return keras.metrics.categorical_accuracy(y_true, y_pred)
            if os.path.exists(self.model_path):
                self.model = keras.models.load_model(
                    self.model_path,
                    custom_objects={'weighted_categorical_accuracy': weighted_categorical_accuracy}
                )
            if os.path.exists(self.scaler_path):
                self.scaler = joblib.load(self.scaler_path)
        except Exception as e:
            st.error(f"Error loading model: {e}")

    def extract_advanced_mfcc_features(self, data, sr, n_mfcc=40):
        try:
            mfccs = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=n_mfcc, n_fft=2048, hop_length=512)
            d1 = librosa.feature.delta(mfccs)
            d2 = librosa.feature.delta(mfccs, order=2)
            return np.concatenate([
                np.mean(mfccs,axis=1), np.std(mfccs,axis=1), stats.skew(mfccs,axis=1),
                np.mean(d1,axis=1),    np.std(d1,axis=1),    stats.skew(d1,axis=1),
                np.mean(d2,axis=1),    np.std(d2,axis=1),    stats.skew(d2,axis=1)
            ])
        except:
            return np.zeros(n_mfcc * 9)

    def extract_fbse_features(self, data, sr, n_bands=10):
        try:
            stft = librosa.stft(data)
            psd = np.abs(stft)**2
            freq_bands = np.linspace(0, sr//2, n_bands+1)
            entropy_features = []
            for i in range(n_bands):
                s = int(freq_bands[i]*len(psd)/(sr//2))
                e = int(freq_bands[i+1]*len(psd)/(sr//2))
                if e > s:
                    bp = np.mean(psd[s:e], axis=0)
                    bp_norm = bp / (np.sum(bp)+1e-10)
                    entropy_features.append(np.mean(-np.sum(bp_norm*np.log(bp_norm+1e-10))))
                else:
                    entropy_features.append(0.0)
            return np.array(entropy_features)
        except:
            return np.zeros(n_bands)

    def extract_enhanced_melspectrogram(self, data, sr, n_mels=128):
        try:
            mel = librosa.feature.melspectrogram(y=data, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            return np.concatenate([np.mean(mel_db,axis=1), np.std(mel_db,axis=1),
                                    np.max(mel_db,axis=1),  np.min(mel_db,axis=1)])
        except:
            return np.zeros(n_mels * 4)

    def extract_wavelet_features(self, data, wavelet='db4', levels=5):
        try:
            coeffs = pywt.wavedec(data, wavelet, level=levels)
            wf = []
            for c in coeffs:
                if len(c)>0:
                    wf.extend([np.mean(np.abs(c)), np.std(c), np.max(np.abs(c)), np.sum(c**2)])
                else:
                    wf.extend([0.0,0.0,0.0,0.0])
            return np.array(wf)
        except:
            return np.zeros(levels*4+4)

    def extract_sequence_features(self, data, sr, frame_length=2048, hop_length=512):
        try:
            mfccs = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=13, n_fft=frame_length, hop_length=hop_length)
            return np.concatenate([np.mean(np.abs(np.diff(mfccs,axis=1)),axis=1), np.mean(mfccs,axis=1)])
        except:
            return np.zeros(26)

    def extract_spectral_features(self, data, sr):
        try:
            sc = librosa.feature.spectral_centroid(y=data, sr=sr)
            sb = librosa.feature.spectral_bandwidth(y=data, sr=sr)
            sr2 = librosa.feature.spectral_rolloff(y=data, sr=sr)
            sf = librosa.feature.spectral_flatness(y=data)
            zcr = librosa.feature.zero_crossing_rate(data)
            ch = librosa.feature.chroma_stft(y=data, sr=sr)
            try:
                tn = librosa.feature.tonnetz(y=data, sr=sr)
                tn_mean = np.mean(tn)
            except:
                tn_mean = 0.0
            return np.array([np.mean(sc), np.mean(sb), np.mean(sr2),
                             np.mean(sf), np.mean(zcr), np.mean(ch), tn_mean])
        except:
            return np.zeros(7)

    def fourier_bessel_features(self, data, sr, n_coeff=20):
        try:
            t = np.arange(len(data)) / sr
            t_norm = t / (np.max(t) if np.max(t)>0 else 1)
            return np.array([np.sum(data * np.cos(2*np.pi*(i+1)*t_norm))/len(data)
                             for i in range(n_coeff)])
        except:
            return np.zeros(n_coeff)

    def extract_all_features(self, data, sr):
        features = np.concatenate([
            self.extract_advanced_mfcc_features(data, sr, 40),
            self.extract_fbse_features(data, sr, 10),
            self.extract_enhanced_melspectrogram(data, sr, 128),
            self.extract_wavelet_features(data, 'db4', 5),
            self.extract_sequence_features(data, sr),
            self.extract_spectral_features(data, sr),
            self.fourier_bessel_features(data, sr, 20)
        ])
        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, audio_file_path):
        if self.model is None or self.scaler is None:
            return None
        data, sr = librosa.load(audio_file_path, sr=None)
        features = self.extract_all_features(data, sr)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        features_reshaped = features_scaled.reshape(1, 1, -1)
        proba = self.model.predict(features_reshaped, verbose=0)
        pred_idx = np.argmax(proba[0])
        return {
            'class': self.class_names[pred_idx],
            'confidence': float(proba[0][pred_idx]),
            'probabilities': {self.class_names[i]: float(proba[0][i]) for i in range(4)},
            'audio_data': data,
            'sr': sr
        }


# ─── Helper: render charts to bytes ──────────────────────────────────────────
def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    return buf.read()


# ─── Main App ────────────────────────────────────────────────────────────────
def main():
    # Sidebar — Patient Info
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/lungs.png", width=80)
        st.title("Patient Details")
        st.caption("Optional — appears in PDF report")
        pat_name     = st.text_input("Patient Name",     placeholder="Enter Patient Name")
        pat_age      = st.text_input("Age",              placeholder="Enter Age")
        pat_gender   = st.selectbox("Gender",            ["N/A", "Male", "Female", "Other"])
        pat_id       = st.text_input("Patient ID",       placeholder="Eg. P-00123")
        pat_clinician= st.text_input("Clinician",        placeholder="Eg. Dr. Smith")
        st.divider()
        st.caption("Model Files")
        if not os.path.exists('lung_sound_model_best.keras'):
            mf = st.file_uploader("Upload .keras model", type=["keras","h5"])
            if mf:
                with open('lung_sound_model_best.keras','wb') as f: f.write(mf.getbuffer())
                st.success("Model saved!")
        else:
            st.success("✅ Model loaded")
        if not os.path.exists('scaler.pkl'):
            sf = st.file_uploader("Upload scaler (.pkl)", type=["pkl"])
            if sf:
                with open('scaler.pkl','wb') as f: f.write(sf.getbuffer())
                st.success("Scaler saved!")
        else:
            st.success("✅ Scaler loaded")

    patient_info = {
        'name': pat_name or 'N/A',
        'age': pat_age or 'N/A',
        'gender': pat_gender,
        'pid': pat_id or 'N/A',
        'clinician': pat_clinician or 'N/A'
    }

    # ── Main Header
    st.title("Lung Sound Classifier ")
    st.markdown("**4-Class AI Screening** · Normal · Asthma · COPD · Pneumonia")
    st.divider()

    # ── Model check
    model_ready = os.path.exists('lung_sound_model_best.keras') and os.path.exists('scaler.pkl')
    if not model_ready:
        st.warning("⚠️ Upload model and scaler files in the sidebar to begin.")
        return

    # ── Audio Upload
    uploaded_file = st.file_uploader(
        "Upload lung sound audio",
        type=["wav", "mp3", "ogg"],
        help="Supports WAV, MP3, OGG. Recommended: 5–15 seconds of chest auscultation recording."
    )

    if not uploaded_file:
        # Show class info cards
        st.subheader("Detectable Conditions")
        cols = st.columns(4)
        info = [
            ("Normal","Clear breath sounds\nNo abnormality detected","#d4edda","#28a745"),
            ("Asthma","Wheezing, prolonged\nexpiratory phase","#fff3cd","#ffc107"),
            ("COPD","Decreased sounds,\ncrackles, barrel chest","#fde8d2","#fd7e14"),
            ("Pneumonia","Crackles, bronchial\nbreathing, dullness","#f8d7da","#dc3545"),
        ]
        for col, ( name, desc, bg, border) in zip(cols, info):
            with col:
                st.markdown(f"""
                <div style='background:{bg}; border:2px solid {border};
                     border-radius:12px; padding:14px; text-align:center;
                     height:130px;'>
                  <div style='font-size:1.8rem'></div>
                  <div style='font-weight:700; font-size:1rem'>{name}</div>
                  <div style='font-size:0.8rem; color:#555; margin-top:4px'>{desc}</div>
                </div>""", unsafe_allow_html=True)
        return

    st.audio(uploaded_file)

    if st.button(" Analyze Lung Sounds"):
        with st.spinner("Extracting features and running AI inference…"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name

            predictor = LungSoundPredictor()
            result = predictor.predict(temp_path)
            os.unlink(temp_path)

        if not result:
            st.error("Prediction failed. Check model/scaler files.")
            return

        # ── Compute risk score
        risk_score = compute_risk_score(result['class'], result['confidence'], result['probabilities'])
        risk_level, risk_color = risk_level_label(risk_score)
        cfg = RISK_CONFIG[result['class']]

        # ── Layout: 3 columns for KPI
        st.divider()
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(f"""<div class='metric-box'>
                <div style='font-size:0.8rem;color:#666'>Diagnosis</div>
                <div style='font-size:1.6rem;font-weight:800;color:{cfg["color"]}'>{cfg["emoji"]} {result['class']}</div>
                <div style='font-size:0.8rem;color:#888'>{cfg["level"]} Risk</div>
            </div>""", unsafe_allow_html=True)
        with k2:
            st.markdown(f"""<div class='metric-box'>
                <div style='font-size:0.8rem;color:#666'>Model Confidence</div>
                <div style='font-size:1.6rem;font-weight:800;color:#1a73e8'>{result['confidence']*100:.1f}%</div>
                <div style='font-size:0.8rem;color:#888'>of prediction</div>
            </div>""", unsafe_allow_html=True)
        with k3:
            st.markdown(f"""<div class='metric-box'>
                <div style='font-size:0.8rem;color:#666'>Risk Score</div>
                <div style='font-size:1.6rem;font-weight:800;color:{risk_color}'>{risk_score:.1f}<span style='font-size:1rem'>/100</span></div>
                <div style='font-size:0.8rem;color:#888'>{risk_level} Risk Level</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Probability Chart + Risk Gauge side by side
        left_col, right_col = st.columns([3, 2])

        with left_col:
            st.markdown("<div class='section-header'>Classification Probabilities</div>", unsafe_allow_html=True)
            fig_proba, ax = plt.subplots(figsize=(7, 3.5))
            fig_proba.patch.set_facecolor('white')
            classes = list(result['probabilities'].keys())
            probs   = [result['probabilities'][c]*100 for c in classes]
            bar_colors = [cfg['color'] if c == result['class'] else '#ced4da' for c in classes]
            bars = ax.barh(classes, probs, color=bar_colors, height=0.5, edgecolor='white')
            ax.set_xlim(0, 110)
            ax.set_xlabel('Probability (%)', fontsize=9)
            ax.grid(axis='x', alpha=0.3)
            ax.spines[['top','right']].set_visible(False)
            for bar, prob in zip(bars, probs):
                ax.text(bar.get_width()+1.5, bar.get_y()+bar.get_height()/2,
                        f'{prob:.1f}%', va='center', fontsize=9, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig_proba)
            proba_bytes = fig_to_bytes(fig_proba)
            plt.close(fig_proba)

        with right_col:
            st.markdown("<div class='section-header'>Risk Score Breakdown</div>", unsafe_allow_html=True)
            risk_items = [
                ("Diagnosis Severity", RISK_CONFIG[result['class']]['base_risk'], 100, cfg['color']),
                ("Uncertainty Factor", (1-result['confidence'])*30, 30, '#6c757d'),
                ("Differential Risk",  (1-result['probabilities'][result['class']])*20, 20, '#17a2b8'),
            ]
            for label, val, max_val, color in risk_items:
                pct = int(val/max_val*100)
                st.markdown(f"""
                <div style='margin-bottom:10px'>
                  <div style='display:flex;justify-content:space-between;font-size:0.82rem;margin-bottom:2px'>
                    <span>{label}</span><span style='font-weight:700'>{val:.1f}/{max_val}</span>
                  </div>
                  <div class='risk-bar-container'>
                    <div class='risk-bar' style='width:{pct}%;background:{color}'></div>
                  </div>
                </div>""", unsafe_allow_html=True)
            st.markdown(f"""
            <div style='background:{risk_color}22; border:2px solid {risk_color};
                 border-radius:10px; padding:10px; text-align:center; margin-top:8px'>
              <div style='font-size:0.85rem;color:#333'>Composite Risk Score</div>
              <div style='font-size:2rem;font-weight:900;color:{risk_color}'>{risk_score:.1f}</div>
              <div style='font-size:0.85rem;font-weight:600;color:{risk_color}'>{risk_level} RISK</div>
            </div>""", unsafe_allow_html=True)

        # ── Waveform
        with st.expander(" Audio Waveform"):
            fig_wave, ax2 = plt.subplots(figsize=(10, 2.5))
            fig_wave.patch.set_facecolor('white')
            t = np.arange(len(result['audio_data'])) / result['sr']
            ax2.plot(t, result['audio_data'], color='#1a73e8', linewidth=0.5)
            ax2.set_xlabel('Time (s)', fontsize=9)
            ax2.set_ylabel('Amplitude', fontsize=9)
            ax2.grid(alpha=0.2)
            ax2.spines[['top','right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_wave)
            wave_bytes = fig_to_bytes(fig_wave)
            plt.close(fig_wave)
        
            # Generate wave bytes without showing
            fig_wave_hidden, ax_h = plt.subplots(figsize=(10, 2.5))
            fig_wave_hidden.patch.set_facecolor('white')
            t = np.arange(len(result['audio_data'])) / result['sr']
            ax_h.plot(t, result['audio_data'], color='#1a73e8', linewidth=0.5)
            ax_h.set_xlabel('Time (s)'); ax_h.set_ylabel('Amplitude')
            plt.tight_layout()
            wave_bytes = fig_to_bytes(fig_wave_hidden)
            plt.close(fig_wave_hidden)

        # ── Recommendations
        st.markdown("<div class='section-header'>🩺 Clinical Recommendations</div>", unsafe_allow_html=True)
        recs, extra_notes = get_recommendations(result['class'], risk_score, result['confidence'])

        tab1, tab2, tab3, tab4 = st.tabs(["⚡ Immediate", "🏃 Lifestyle", "🔬 Follow-up", "📊 Monitoring"])
        
        with tab1:
            if recs['immediate']:
                for r in recs['immediate']:
                    urgency = "rec-card rec-urgent" if "URGENT" in r or "ER" in r else "rec-card"
                    st.markdown(f"<div class='{urgency}'>{r}</div>", unsafe_allow_html=True)
            else:
                st.success("✅ No immediate action required.")

        with tab2:
            for r in recs['lifestyle']:
                st.markdown(f"<div class='rec-card'>{r}</div>", unsafe_allow_html=True)

        with tab3:
            for r in recs['followup']:
                st.markdown(f"<div class='rec-card'>{r}</div>", unsafe_allow_html=True)

        with tab4:
            for r in recs['monitoring']:
                st.markdown(f"<div class='rec-card'>{r}</div>", unsafe_allow_html=True)

        if extra_notes:
            st.warning("**Additional Notes:** " + " | ".join(extra_notes))

        # ── PDF Report
        st.markdown("<div class='section-header'>📄 Medical Report</div>", unsafe_allow_html=True)
        pdf_bytes = generate_pdf_report(result, risk_score, patient_info, proba_bytes, wave_bytes)
        filename = f"lung_report_{result['class']}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        st.download_button(
            label="⬇️ Download PDF Medical Report",
            data=pdf_bytes,
            file_name=filename,
            mime="application/pdf",
            help="Includes diagnosis, probabilities, risk breakdown, recommendations, and waveform."
        )

        st.caption("⚠️ This AI screening tool is for educational/research use only. Always consult a qualified clinician for diagnosis and treatment.")


if __name__ == "__main__":
    main()