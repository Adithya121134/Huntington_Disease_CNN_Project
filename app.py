import os
import uuid

from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from agents.facial_agent import FacialAgent
from agents.fusion_agent import FusionAgent
from agents.gait_agent import GaitAgent
from agents.genetic_agent import GeneticAgent
from agents.preprocessor import Preprocessor
from agents.speech_agent import SpeechAgent
from agents.xai_agent import XAIAgent

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(app.root_path, 'uploads')
OUTPUT_FOLDER = os.path.join(app.root_path, 'outputs')
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mpeg', 'mpg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Instantiate agents
preprocessor = Preprocessor()
facial_agent = FacialAgent()
gait_agent = GaitAgent()
speech_agent = SpeechAgent()
genetic_agent = GeneticAgent()
fusion_agent = FusionAgent()
xai_agent = XAIAgent()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


# Custom Canvas for dynamic headers/footers
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        
        # Header (Top margin is 25mm = 70.8pt from top, drawing at Y = 800)
        self.setStrokeColor(colors.HexColor("#1A365D"))
        self.setLineWidth(0.5)
        self.line(20 * mm, 280 * mm, 190 * mm, 280 * mm)
        
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#2D3748"))
        self.drawString(20 * mm, 282 * mm, "HD-DETECT CLINICAL METRIC PLATFORM")
        
        self.setFont("Helvetica", 8)
        self.drawRightString(190 * mm, 282 * mm, "RESEARCH USE ONLY")
        
        # Footer (Bottom margin is 25mm = 70.8pt, drawing at Y = 15mm)
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.line(20 * mm, 18 * mm, 190 * mm, 18 * mm)
        
        current_date_str = datetime.now().strftime("%Y-%m-%d")
        self.drawString(20 * mm, 12 * mm, f"Date: {current_date_str}")
        self.drawCentredString(105 * mm, 12 * mm, "HD-Detect Report Generator")
        self.drawRightString(190 * mm, 12 * mm, f"Page {self._pageNumber} of {page_count}")
        
        self.restoreState()

def generate_pdf(results, output_path):
    # Setup document with exactly requested A4 sizes and margins
    # A4 dimensions: 210mm x 297mm
    # Margins: Top/Bottom 25mm, Left/Right 20mm
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=25 * mm,
        bottomMargin=25 * mm
    )

    styles = getSampleStyleSheet()
    
    # Custom Palette
    primary_color = colors.HexColor("#1A365D")   # Deep Blue
    secondary_color = colors.HexColor("#2B6CB0") # Medium Blue
    text_dark = colors.HexColor("#2D3748")       # Charcoal Text
    light_bg = colors.HexColor("#F7FAFC")        # Off-white

    # Custom Typography Styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=primary_color,
        alignment=1, # Center
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=secondary_color,
        alignment=1, # Center
        spaceAfter=12
    )

    meta_style = ParagraphStyle(
        'MetaText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=11,
        textColor=text_dark,
        alignment=1 # Center
    )

    section_heading = ParagraphStyle(
        'SecHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=primary_color,
        spaceBefore=14,
        spaceAfter=6
    )

    normal_text = ParagraphStyle(
        'NormalText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13,
        textColor=text_dark
    )

    justified_text = ParagraphStyle(
        'JustifiedText',
        parent=normal_text,
        alignment=4 # Justify
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=10,
        textColor=colors.white,
        alignment=0 # Left
    )

    table_header_style_center = ParagraphStyle(
        'TableHeaderCenter',
        parent=table_header_style,
        alignment=1 # Center
    )

    table_body_style = ParagraphStyle(
        'TableBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10,
        textColor=text_dark,
        alignment=0 # Left
    )

    table_body_style_center = ParagraphStyle(
        'TableBodyCenter',
        parent=table_body_style,
        alignment=1 # Center
    )

    story = []

    # --- 1. HEADER SECTION ---
    story.append(Paragraph("HD-Detect &mdash; Huntington's Disease Risk Analysis Report", title_style))
    story.append(Paragraph("MM-HDTF Framework &bull; Research Use Only", subtitle_style))
    
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    v_meta = results.get("video_metadata", {})
    video_name = v_meta.get("video_name", "N/A")
    patient_id = results.get("patient_id", "Patient-HD-MDF9")
    
    meta_info = f"<b>Analysis Date:</b> {current_time} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Patient ID:</b> {patient_id} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Video Source:</b> {video_name}"
    story.append(Paragraph(meta_info, meta_style))
    story.append(Spacer(1, 15))

    # --- 2. SUMMARY SECTION (ROUNDED INFO BOX) ---
    fusion = results.get("fusion_results", {})
    final_score = fusion.get("final_risk_score")
    category = fusion.get("risk_category", "Low Risk")
    recommendation = fusion.get("recommendation", "")
    
    # Select category alert color
    category_color = "#2F855A" # Forest Green
    if category == "Inconclusive":
        category_color = "#718096" # Slate Gray
    elif "Moderate" in category:
        category_color = "#DD6B20" # Dark Orange
    elif "High" in category or "Very High" in category:
        category_color = "#C53030" # Crimson Red

    # Custom styling for alignment
    rec_title_style = ParagraphStyle(
        'RecTitle',
        parent=normal_text,
        fontName='Helvetica-Bold',
        fontSize=11,
        textColor=colors.HexColor("#1A365D"),
        spaceAfter=4
    )
    rec_body_style = ParagraphStyle(
        'RecBody',
        parent=normal_text,
        fontSize=9.5,
        leading=13,
        textColor=text_dark
    )
    score_title_style = ParagraphStyle(
        'ScoreTitle',
        parent=normal_text,
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#718096"),
        alignment=1, # Center
        spaceAfter=2
    )
    score_num_style = ParagraphStyle(
        'ScoreNum',
        parent=normal_text,
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor(category_color),
        alignment=1, # Center
        spaceAfter=2
    )
    category_lbl_style = ParagraphStyle(
        'CategoryLbl',
        parent=normal_text,
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor(category_color),
        alignment=1 # Center
    )

    left_flow = [
        Paragraph("RISK ASSESSMENT SUMMARY", rec_title_style),
        Spacer(1, 4),
    ]
    if category == "Inconclusive":
        reason_str = fusion.get("reason", "")
        left_flow.append(Paragraph(f"<b>Overall Status:</b> INCONCLUSIVE<br/><b>Reason:</b> {reason_str}<br/><b>Recommendation:</b> {recommendation}", rec_body_style))
    else:
        left_flow.append(Paragraph(f"<b>Recommendation:</b><br/>{recommendation}", rec_body_style))

    score_text = "N/A" if category == "Inconclusive" else (f"{final_score:.4f}" if final_score is not None else "N/A")

    right_flow = [
        Paragraph("OVERALL RISK SCORE", score_title_style),
        Paragraph(score_text, score_num_style),
        Paragraph(category.upper(), category_lbl_style)
    ]

    summary_table = Table([[left_flow, right_flow]], colWidths=[100 * mm, 70 * mm])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), light_bg),
        ('BOX', (0,0), (-1,-1), 1.5, colors.HexColor(category_color)),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 12),
        ('TOPPADDING', (0,0), (-1,-1), 12),
        ('LEFTPADDING', (0,0), (-1,-1), 12),
        ('RIGHTPADDING', (0,0), (-1,-1), 12),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 15))

    # --- 3. VISUAL SUMMARY SECTION ---
    facial_res = results.get("facial_results", {})
    gait_res = results.get("gait_results", {})
    speech_res = results.get("speech_results", {})
    genetic_res = results.get("genetic_results", {})

    def get_indicator(res):
        if res.get("status") == "skipped":
            return '<font color="#E53E3E" size="11"><b>[X]</b></font> <font color="#718096">Skipped</font>'
        return '<font color="#38A169" size="11"><b>[V]</b></font> <font color="#2D3748">Active</font>'

    visual_html = f"""
    <b>MODALITIES PROCESSING STATUS</b><br/><br/>
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    Facial Module: {get_indicator(facial_res)}
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    Gait Module: {get_indicator(gait_res)}
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    Speech Module: {get_indicator(speech_res)}
    &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    Genetic Module: {get_indicator(genetic_res)}
    """
    visual_box = Table([[Paragraph(visual_html, normal_text)]], colWidths=[170 * mm])
    visual_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#EDF2F7")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(visual_box)
    story.append(Spacer(1, 15))

    # --- 4. VIDEO METADATA GRID ---
    metadata_html = f"""
    <font size="11" color="#1A365D"><b>VIDEO VALIDATION & ACOUSTIC PARAMETERS</b></font><br/><br/>
    <table width="100%" border="0" cellpadding="2">
        <tr>
            <td width="30%"><b>Duration:</b> {v_meta.get('duration', 'N/A')} s</td>
            <td width="30%"><b>Frame Rate (FPS):</b> {v_meta.get('fps', 'N/A')}</td>
            <td width="40%"><b>Container Resolution:</b> {v_meta.get('width', 'N/A')} x {v_meta.get('height', 'N/A')}</td>
        </tr>
        <tr>
            <td><b>Total Frames:</b> {v_meta.get('readable_frames', 'N/A')}</td>
            <td><b>Corrupted Frames:</b> {v_meta.get('corrupted_frames', 'N/A')}</td>
            <td><b>Audio Channels Exists:</b> {"Yes" if v_meta.get("audio_exists") else "No"}</td>
        </tr>
        <tr>
            <td><b>Face Frame Tracks:</b> {v_meta.get('face_detections', 'N/A')}</td>
            <td><b>Pose Joint Tracks:</b> {v_meta.get('pose_detections', 'N/A')}</td>
            <td><b>Overall Confidence:</b> {fusion.get('confidence_score', 0.0) * 100:.1f}%</td>
        </tr>
    </table>
    """
    meta_box = Table([[Paragraph(metadata_html, normal_text)]], colWidths=[170 * mm])
    meta_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), light_bg),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(meta_box)
    story.append(Spacer(1, 15))

    # --- 5. PIPELINE WARNINGS & CORRUPTION LOGS ---
    warnings_list = []
    
    if facial_res.get("status") == "skipped":
        warnings_list.append("<b>[Facial Module]</b>: Skipped. Reason: No frontal face detected in the uploaded video.")
    if speech_res.get("status") == "skipped":
        warnings_list.append("<b>[Speech Module]</b>: Skipped. Reason: No speech detected in video audio channel.")
    if genetic_res.get("status") == "skipped":
        warnings_list.append("<b>[Genetic Module]</b>: Skipped. Reason: CAG repeat length is 0 (Unknown).")
    if v_meta.get("fps", 0.0) < 15:
        warnings_list.append("<b>[Video Quality]</b>: Low FPS detected. Sub-optimal optical flow calculations.")
        
    for name, r_key in [("Facial", facial_res), ("Gait", gait_res), ("Speech", speech_res), ("Genetic", genetic_res)]:
        if "Low confidence" in str(r_key.get("confidence", "")):
            warnings_list.append(f"<b>[{name} Module]</b>: Low confidence reported by model entropy thresholds.")

    if not warnings_list:
        warnings_html = "<b>SYSTEM HEALTH CHECKS:</b> All pipeline modules passed acquisition control checks successfully."
    else:
        warnings_html = "<b>SYSTEM HEALTH WARNINGS:</b><br/>" + "<br/>".join([f"&nbsp;&nbsp;&bull;&nbsp;&nbsp;{w}" for w in warnings_list])

    warnings_box = Table([[Paragraph(warnings_html, normal_text)]], colWidths=[170 * mm])
    warnings_box.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#FFF5F5") if warnings_list else colors.HexColor("#F0FFF4")),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor("#FEB2B2") if warnings_list else colors.HexColor("#9AE6B4")),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(warnings_box)
    
    # Page Break to separate summary and tables nicely
    story.append(PageBreak())

    # --- 6. AGENT BREAKDOWN TABLE ---
    story.append(Paragraph("Multi-Modal Inference Attributions", section_heading))
    story.append(Spacer(1, 4))
    
    # Columns: Modality, Algorithm, Status, Risk, Confidence, Contribution, Finding / Reason
    # Total printable width: A4 = 210mm - 40mm margins = 170mm
    col_widths = [24*mm, 30*mm, 15*mm, 15*mm, 18*mm, 18*mm, 50*mm]
    
    table_data = [[
        Paragraph("Modality", table_header_style),
        Paragraph("Algorithm", table_header_style),
        Paragraph("Status", table_header_style_center),
        Paragraph("Risk Score", table_header_style_center),
        Paragraph("Confidence", table_header_style_center),
        Paragraph("Contribution", table_header_style_center),
        Paragraph("Finding / Reason", table_header_style)
    ]]

    xai = results.get("explanation", {})
    breakdown_list = xai.get("breakdown", [])
    
    # Setup mapping details
    alg_details = {
        "Facial Micro-expression": ("3D ResNet + RAFT", facial_res),
        "Gait Analysis": ("GAT + TDE", gait_res),
        "Speech Biomarkers": ("W2V + LSTM + Attn", speech_res),
        "Genetic Risk (CAG)": ("PRS + BCN", genetic_res)
    }

    for item in breakdown_list:
        modality = item.get("modality", "")
        contrib = item.get("contribution_pct", 25.0)
        
        alg_name, res = alg_details.get(modality, ("N/A", {}))
        
        if res.get("status") == "skipped":
            status_lbl = "Skipped"
            score_val = "N/A"
            conf_val_lbl = "0%"
            if modality == "Facial Micro-expression":
                total_v_frames = v_meta.get("readable_frames", 0)
                face_v_frames = res.get("frames_with_face", 0)
                finding_lbl = f"No reliable frontal face detected across the video (Detections: {face_v_frames} / {total_v_frames})"
            else:
                finding_lbl = res.get("reason", "Analysis skipped")
        else:
            if modality == "Gait Analysis":
                status_lbl = res.get("gait_status", "Active")
                prob_pct = (res.get("disease_probability") or 0.0) * 100
                score_val = f"{prob_pct:.1f}%"
                conf_val_lbl = str(res.get("confidence", ""))
                wq = res.get("walking_quality", "Good")
                finding_lbl = f"{res.get('finding', '')} (Walking Quality: {wq})"
            elif modality == "Facial Micro-expression":
                status_lbl = "Completed"
                score_val = f"{(res.get('risk_score') or 0.0):.4f}"
                raw_conf = res.get("confidence_score")
                conf_val_lbl = f"{raw_conf * 100:.1f}%" if raw_conf is not None else str(res.get("confidence", "High"))
                frames_used = res.get("usable_frames", len(results.get("facial_results", {}).get("facial_embedding", [])))
                finding_lbl = f"{res.get('finding', '')} (Face Detections: Successful, Frames Used: {frames_used})"
            else:
                status_lbl = "Completed"
                score_val = f"{(res.get('risk_score') or 0.0):.4f}"
                raw_conf = res.get("confidence_score")
                if raw_conf is not None:
                    conf_val_lbl = f"{raw_conf * 100:.1f}%"
                else:
                    conf_val_lbl = str(res.get("confidence", ""))
                finding_lbl = res.get("finding", "Normal patterns detected")
        
        table_data.append([
            Paragraph(modality, table_body_style),
            Paragraph(alg_name, table_body_style),
            Paragraph(status_lbl, table_body_style_center),
            Paragraph(score_val, table_body_style_center),
            Paragraph(conf_val_lbl, table_body_style_center),
            Paragraph(f"{contrib:.1f}%", table_body_style_center),
            Paragraph(finding_lbl, table_body_style)
        ])

    attrib_table = Table(table_data, colWidths=col_widths, repeatRows=1)
    
    # Table Grid & Style Setup
    t_style = TableStyle([
        ('BACKGROUND', (0,0), (-1,0), primary_color),
        ('ALIGN', (0,0), (-1,0), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 5),
        ('RIGHTPADDING', (0,0), (-1,-1), 5),
    ])
    
    # Alternate row colors dynamically
    for i in range(1, len(table_data)):
        bg_col = light_bg if i % 2 == 1 else colors.white
        t_style.add('BACKGROUND', (0, i), (-1, i), bg_col)
        
    attrib_table.setStyle(t_style)
    story.append(attrib_table)
    story.append(Spacer(1, 15))

    # --- 7. EXPLANATION SECTION (CLINICAL INTERPRETATION) ---
    story.append(Paragraph("Clinical Interpretation", section_heading))
    story.append(Spacer(1, 4))
    
    explanation_txt = xai.get("explanation", "")
    story.append(Paragraph(explanation_txt, justified_text))
    story.append(Spacer(1, 8))
    
    clinical_narrative = xai.get("clinical_note", "")
    # Add a horizontal line and output narratives
    story.append(Paragraph(f"<i>{clinical_narrative.replace(chr(10), '<br/>')}</i>", justified_text))
    story.append(Spacer(1, 15))

    # --- 8. WARNING SHADED BOX ---
    warning_box_text = (
        "<b>WARNING:</b> This report is generated by an AI research system. It is not a medical diagnosis. "
        "Clinical interpretation should only be performed by qualified healthcare professionals."
    )
    warning_p = Table([[Paragraph(warning_box_text, normal_text)]], colWidths=[170 * mm])
    warning_p.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor("#FEFCBF")), # Shaded yellow background
        ('BOX', (0,0), (-1,-1), 1.0, colors.HexColor("#ECC94B")),
        ('TOPPADDING', (0,0), (-1,-1), 10),
        ('BOTTOMPADDING', (0,0), (-1,-1), 10),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    
    story.append(KeepTogether([warning_p]))

    # Build the document using simple doc templates
    doc.build(story, canvasmaker=NumberedCanvas)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/analyse', methods=['POST'])
def analyse():
    if 'video' not in request.files:
        return "No video file provided", 400
    
    file = request.files['video']
    if file.filename == '':
        return "No selected video file", 400

    if not allowed_file(file.filename):
        return "Invalid file format. Allowed formats: mp4, avi, mov", 400

    cag_value = request.form.get('cag_repeat', type=int)
    # Support 0 for unknown/skipped genetic analysis
    if cag_value is None or not (cag_value == 0 or 10 <= cag_value <= 100):
        return "CAG repeat length must be 0 or between 10 and 100", 400

    # Step 1: Save uploaded video with a unique filename
    print("[STATUS LOG] Step 1: Saving uploaded video file...")
    filename = secure_filename(file.filename)
    unique_filename = f"{uuid.uuid4().hex}_{filename}"
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    file.save(video_path)
    print(f"[STATUS LOG] Video saved to: {video_path}")

    # Step 2: Preprocess video
    print("[STATUS LOG] Step 2: Running Preprocessor...")
    try:
        prep_data = preprocessor.preprocess(video_path)
    except Exception as e:
        return f"Preprocessing error: {e!s}", 400
    
    face_frames = prep_data["face_frames"]
    pose_frames = prep_data["pose_frames"]
    audio_path = prep_data["audio_path"]
    has_face = prep_data.get("has_face", True)
    has_gait = prep_data.get("has_gait", True)
    has_speech = prep_data.get("has_speech", True)
    detected_modality = prep_data.get("detected_modality", "UNKNOWN")

    print(f"[PIPELINE LOG] Preprocessing complete. Category: {detected_modality}")
    print(f"[PIPELINE LOG] Modality Flags -> Face: {has_face}, Gait: {has_gait}, Speech: {has_speech}")
    print("[PIPELINE LOG] Agent Dispatch Status:")
    print(f"  {'[OK]' if has_face else '[SKIP]'} Facial Agent: {'Executing' if has_face else 'Skipping'}")
    print(f"  {'[OK]' if has_gait else '[SKIP]'} Gait Agent: {'Executing' if has_gait else 'Skipping'}")
    print(f"  {'[OK]' if has_speech else '[SKIP]'} Speech Agent: {'Executing' if has_speech else 'Skipping'}")

    # Run active agents in parallel using a ThreadPoolExecutor to drastically reduce inference time
    from concurrent.futures import ThreadPoolExecutor
    print("[STATUS LOG] Running Clinical Biomarker Agents in parallel...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_facial = executor.submit(facial_agent.analyse, face_frames, video_path=video_path, has_face=has_face)
        future_gait = executor.submit(gait_agent.analyse, pose_frames, has_gait=has_gait)
        future_speech = executor.submit(speech_agent.analyse, audio_path, has_speech=has_speech)
        future_genetic = executor.submit(genetic_agent.analyse, cag_value)

        facial_score = future_facial.result()
        gait_score = future_gait.result()
        speech_score = future_speech.result()
        genetic_score = future_genetic.result()

    print(f"[STATUS LOG] Facial Agent complete: {facial_score}")
    print(f"[STATUS LOG] Gait Agent complete: {gait_score}")
    print(f"[STATUS LOG] Speech Agent complete: {speech_score}")
    print(f"[STATUS LOG] Genetic Agent complete: {genetic_score}")

    # Step 7: Fusion Agent
    print("[STATUS LOG] Step 7: Running Fusion Agent...")
    fused_results = fusion_agent.fuse(facial_score, gait_score, speech_score, genetic_score)
    print(f"[STATUS LOG] Fusion Agent complete: {fused_results}")

    # Step 8: XAI Agent
    print("[STATUS LOG] Step 8: Running XAI Agent...")
    explanation = xai_agent.explain(facial_score, gait_score, speech_score, genetic_score, fused_results)
    print(f"[STATUS LOG] XAI Agent complete: {explanation}")

    # Combined results
    results = {
        "facial_results": facial_score,
        "gait_results": gait_score,
        "speech_results": speech_score,
        "genetic_results": genetic_score,
        "fusion_results": fused_results,
        "explanation": explanation,
        "video_metadata": {
            "duration": prep_data.get("duration", 0.0),
            "fps": prep_data.get("fps", 0.0),
            "width": prep_data.get("width", 0),
            "height": prep_data.get("height", 0),
            "readable_frames": prep_data.get("readable_frames", 0),
            "corrupted_frames": prep_data.get("corrupted_frames", 0),
            "face_detections": prep_data.get("face_detections", 0),
            "pose_detections": prep_data.get("pose_detections", 0),
            "audio_exists": prep_data.get("audio_exists", False),
            "video_name": filename
        }
    }

    # Step 9: Generate PDF report
    print("[STATUS LOG] Step 9: Generating PDF Report...")
    pdf_filename = f"report_{uuid.uuid4().hex}.pdf"
    pdf_path = os.path.join(app.config['OUTPUT_FOLDER'], pdf_filename)
    generate_pdf(results, pdf_path)
    print(f"[STATUS LOG] PDF generated and saved to: {pdf_path}")

    # Step 10: Render result page
    print("[STATUS LOG] Step 10: Rendering result.html...")
    pdf_download_url = url_for('download_output', filename=pdf_filename)
    return render_template('result.html', results=results, pdf_download_url=pdf_download_url)

@app.route('/outputs/<filename>')
def download_output(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

if __name__ == "__main__":
    import os
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    app.run(debug=True, port=5000)
