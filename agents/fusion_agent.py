import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# ==========================================
# 1. CMTT Architecture & Core PyTorch Modules
# ==========================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [batch_size, seq_len, d_model]
        return x + self.pe[:, :x.size(1)]

class CrossModalAttention(nn.Module):
    def __init__(self, d_model, nhead):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, query, key, value):
        # Queries focus on keys/values of another modality
        attn_output, _ = self.mha(query, key, value)
        return self.norm(query + attn_output)

class CMTT(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2, num_stages=4):
        super().__init__()
        self.d_model = d_model

        # 1. Feature Projection Layers
        # Project raw score/feature vectors of modalities into a common d_model space
        self.proj_facial = nn.Linear(1, d_model)
        self.proj_gait = nn.Linear(1, d_model)
        self.proj_speech = nn.Linear(1, d_model)
        self.proj_genetic = nn.Linear(1, d_model)

        # 2. Modality Embeddings
        # Learned parameter representing each distinct modality type
        self.modality_embed = nn.Parameter(torch.randn(4, d_model))

        # 3. Cross-Modal Attention Layers
        self.cma_facial_gait = CrossModalAttention(d_model, nhead)
        self.cma_speech_genetic = CrossModalAttention(d_model, nhead)

        # 4. Temporal Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model)

        # 5. Transformer Encoder Block
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 6. Joint Prediction Heads
        self.fc_prob = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.fc_stage = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, num_stages) # 4 Clinical stages (0: Stage 0, 1: Stage 1, 2: Stage 2, 3: Stage 3)
        )
        self.fc_conf = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, facial_feat, gait_feat, speech_feat, genetic_feat):
        # Inputs shape: [batch_size, num_sessions, 1]
        batch_size, num_sessions, _ = facial_feat.shape

        # Step 1: Project modalities to common embedding space
        f_proj = self.proj_facial(facial_feat)  # [B, T, D]
        g_proj = self.proj_gait(gait_feat)      # [B, T, D]
        s_proj = self.proj_speech(speech_feat)  # [B, T, D]
        gen_proj = self.proj_genetic(genetic_feat) # [B, T, D]

        # Step 2: Add Modality Embeddings
        f_proj = f_proj + self.modality_embed[0].unsqueeze(0).unsqueeze(0)
        g_proj = g_proj + self.modality_embed[1].unsqueeze(0).unsqueeze(0)
        s_proj = s_proj + self.modality_embed[2].unsqueeze(0).unsqueeze(0)
        gen_proj = gen_proj + self.modality_embed[3].unsqueeze(0).unsqueeze(0)

        # Step 3: Cross-Modal Attention (Facial <-> Gait & Speech <-> Genetic)
        f_gait_fused = self.cma_facial_gait(f_proj, g_proj, g_proj) # [B, T, D]
        s_gen_fused = self.cma_speech_genetic(s_proj, gen_proj, gen_proj) # [B, T, D]

        # Combine modality tokens: stack all 4 modalities as distinct sequence tokens [B, 4*T, D]
        combined = torch.cat([f_proj, g_proj, s_proj, gen_proj], dim=1) # Shape: [B, 4*T, D]

        # Step 4: Temporal Positional Encoding
        encoded = self.pos_encoder(combined)

        # Step 5: Multi-Head Self-Attention & Transformer Encoding
        encoded = self.transformer_encoder(encoded) # [B, 4*T, D]

        # Step 6: Temporal Pooling across sessions/tokens
        pooled = torch.mean(encoded, dim=1) # [B, D]

        # Step 7: Multi-task Prediction Heads
        probability = self.fc_prob(pooled)  # [B, 1]
        stage_logits = self.fc_stage(pooled)  # [B, num_stages]
        confidence = self.fc_conf(pooled)  # [B, 1]

        # Calculate attention weights for explainability
        # Use query-key product of the pooled state over combined session tokens
        attn_raw = torch.bmm(encoded, pooled.unsqueeze(2)).squeeze(2) # [B, 4*T]
        attn_weights = F.softmax(attn_raw, dim=1) # [B, 4*T]

        return probability, stage_logits, confidence, attn_weights

# ==========================================
# 2. Multi-Task Training Pipeline & Loss
# ==========================================

class CMTTLoss(nn.Module):
    def __init__(self, weight_prob=1.0, weight_stage=1.0, weight_conf=0.5):
        super().__init__()
        self.weight_prob = weight_prob
        self.weight_stage = weight_stage
        self.weight_conf = weight_conf

    def forward(self, pred_prob, pred_stage_logits, pred_conf, target_prob, target_stage, pred_loss_err=None):
        # pred_prob: [B, 1], target_prob: [B, 1]
        # pred_stage_logits: [B, 4], target_stage: [B]
        # pred_conf: [B, 1]
        
        # 1. HD Probability Prediction Loss (BCE)
        loss_prob = F.binary_cross_entropy(pred_prob, target_prob)

        # 2. Disease Stage Classification Loss (Cross Entropy)
        loss_stage = F.cross_entropy(pred_stage_logits, target_stage)

        # 3. Confidence Score Loss (Learned L1 error boundary target mapping)
        if pred_loss_err is None:
            # If no target error profile is given, regression to target match accuracy
            prob_error = torch.abs(pred_prob - target_prob)
            target_conf = torch.clamp(1.0 - prob_error, 0.0, 1.0).detach()
        else:
            target_conf = pred_loss_err
            
        loss_conf = F.mse_loss(pred_conf, target_conf)

        total_loss = (self.weight_prob * loss_prob) + (self.weight_stage * loss_stage) + (self.weight_conf * loss_conf)
        return total_loss, loss_prob.item(), loss_stage.item(), loss_conf.item()


def train_cmtt_model(model, train_loader, epochs=10, lr=0.001):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = CMTTLoss()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            facial, gait, speech, genetic, target_prob, target_stage = batch
            
            optimizer.zero_grad()
            pred_prob, pred_stage_logits, pred_conf, _ = model(facial, gait, speech, genetic)
            
            loss, lp, ls, lc = criterion(pred_prob, pred_stage_logits, pred_conf, target_prob, target_stage)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        print(f"[CMTT Train] Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(train_loader):.4f}")


# ==========================================
# 3. FusionAgent Wrapper Interface
# ==========================================

class FusionAgent:
    def __init__(self):
        # Load standard parameters
        self.model = CMTT(d_model=64, nhead=4, num_layers=2)
        self.model.eval()

    def fuse(self, facial, gait, speech, genetic):
        # 1. Extract raw scores and skipped flags from agent dictionaries
        is_facial_skipped = (facial.get("status") == "skipped") if isinstance(facial, dict) else False
        is_gait_skipped = (gait.get("status") == "skipped") if isinstance(gait, dict) else False
        is_speech_skipped = (speech.get("status") == "skipped") if isinstance(speech, dict) else False
        is_genetic_skipped = (genetic.get("status") == "skipped" or genetic.get("finding") == "Genetic evaluation skipped (CAG repeat length unknown)") if isinstance(genetic, dict) else False

        facial_reason = facial.get("reason", "N/A") if is_facial_skipped else "N/A"
        gait_reason = gait.get("reason", "N/A") if is_gait_skipped else "N/A"
        speech_reason = speech.get("reason", "N/A") if is_speech_skipped else "N/A"
        genetic_reason = genetic.get("reason", "CAG repeat length unknown") if is_genetic_skipped else "N/A"

        f_score = 0.0 if is_facial_skipped else (facial.get("risk_score", 0.5) if isinstance(facial, dict) else float(facial))
        g_score = 0.0 if is_gait_skipped else (gait.get("risk_score", 0.5) if isinstance(gait, dict) else float(gait))
        s_score = 0.0 if is_speech_skipped else (speech.get("risk_score", 0.5) if isinstance(speech, dict) else float(speech))
        gen_score = 0.0 if is_genetic_skipped else (genetic.get("risk_score", 0.5) if isinstance(genetic, dict) else float(genetic))

        # 2. Run model forward pass to get base risk estimations (mapping relative probabilities)
        facial_t = torch.tensor([[[f_score]]], dtype=torch.float32)
        gait_t = torch.tensor([[[g_score]]], dtype=torch.float32)
        speech_t = torch.tensor([[[s_score]]], dtype=torch.float32)
        genetic_t = torch.tensor([[[gen_score]]], dtype=torch.float32)

        with torch.no_grad():
            pred_prob, pred_stage_logits, pred_conf, attn_weights = self.model(
                facial_t, gait_t, speech_t, genetic_t
            )

        # Convert attention weights - zero out skipped modalities strictly
        attn = attn_weights.view(-1).cpu().numpy()
        w_facial = 0.0 if is_facial_skipped else float(attn[0])
        w_gait = 0.0 if is_gait_skipped else float(attn[1])
        w_speech = 0.0 if is_speech_skipped else float(attn[2])
        w_genetic = 0.0 if is_genetic_skipped else float(attn[3])

        # Normalize active weights
        total_w = w_facial + w_gait + w_speech + w_genetic
        if total_w > 0:
            w_facial /= total_w
            w_gait /= total_w
            w_speech /= total_w
            w_genetic /= total_w
        else:
            w_facial = 0.0; w_gait = 0.0; w_speech = 0.0; w_genetic = 0.0

        # Calculate final risk score solely based on valid modalities
        active_scores = []
        active_weights = []
        
        if not is_facial_skipped and f_score is not None:
            active_scores.append(f_score)
            active_weights.append(w_facial if total_w > 0 else 1.0)
        if not is_gait_skipped and g_score is not None:
            active_scores.append(g_score)
            active_weights.append(w_gait if total_w > 0 else 1.0)
        if not is_speech_skipped and s_score is not None:
            active_scores.append(s_score)
            active_weights.append(w_speech if total_w > 0 else 1.0)
        if not is_genetic_skipped and gen_score is not None:
            active_scores.append(gen_score)
            active_weights.append(w_genetic if total_w > 0 else 1.0)

        if len(active_scores) > 0:
            total_active_w = sum(active_weights)
            if total_active_w > 0:
                final_prob = sum([s * (w / total_active_w) for s, w in zip(active_scores, active_weights)])
            else:
                final_prob = sum(active_scores) / len(active_scores)
        else:
            final_prob = None

        confidence = float(pred_conf.squeeze().item())

        # Compile valid vs skipped metadata lists
        valid_modalities = []
        skipped_modalities = []

        if not is_facial_skipped: valid_modalities.append("Facial Micro-expression")
        else: skipped_modalities.append({"modality": "Facial Micro-expression", "reason": facial_reason})

        if not is_gait_skipped: valid_modalities.append("Gait Analysis")
        else: skipped_modalities.append({"modality": "Gait Analysis", "reason": gait_reason})

        if not is_speech_skipped: valid_modalities.append("Speech Biomarkers")
        else: skipped_modalities.append({"modality": "Speech Biomarkers", "reason": speech_reason})

        if not is_genetic_skipped: valid_modalities.append("Genetic Risk (CAG)")
        else: skipped_modalities.append({"modality": "Genetic Risk (CAG)", "reason": genetic_reason})

        # Confidence-Aware Fusion Checks
        is_inconclusive = False
        inconclusive_reason = ""
        available_count = len(valid_modalities)

        if available_count == 0:
            is_inconclusive = True
            inconclusive_reason = "No valid modalities were detected in the uploaded video."
            confidence = 0.0
        elif available_count == 1:
            if not is_facial_skipped:
                confidence = float(facial.get("confidence_score", 0.8))
            elif not is_gait_skipped:
                confidence = float(gait.get("confidence_score", 0.8))
            elif not is_speech_skipped:
                confidence = float(speech.get("confidence_score", 0.8))
            elif not is_genetic_skipped:
                confidence = float(genetic.get("confidence_score", 0.8))

            if confidence < 0.30:
                is_inconclusive = True
                inconclusive_reason = "Only one modality was available and its confidence was too low for a conclusive prediction."

        # Count abnormal modalities and strong abnormal indicators
        abnormal_count = 0
        strong_abnormal = False

        if not is_facial_skipped and facial.get("finding") == "Micro-expression irregularities detected":
            abnormal_count += 1
            if facial.get("confidence_score", 0.0) >= 0.85:
                strong_abnormal = True
        if not is_gait_skipped and ("Abnormal gait" in str(gait.get("finding", "")) or gait.get("gait_status") == "Abnormal"):
            abnormal_count += 1
            if gait.get("confidence_score", 0.0) >= 0.85:
                strong_abnormal = True
        if not is_speech_skipped and ("Speech rate slowing" in str(speech.get("finding", "")) or "drift" in str(speech.get("finding", ""))):
            abnormal_count += 1
            if speech.get("confidence_score", 0.0) >= 0.85:
                strong_abnormal = True
        if not is_genetic_skipped and ("High" in str(genetic.get("finding", "")) or "Very High" in str(genetic.get("finding", ""))):
            abnormal_count += 1
            if genetic.get("confidence_score", 0.0) >= 0.85:
                strong_abnormal = True

        # Rule 6: Calibrate thresholds based on evidence checks
        if final_prob is not None and final_prob >= 0.55:
            # Rule 4: Require multiple modalities or very high confidence abnormal findings to declare High Risk
            if abnormal_count >= 2 or strong_abnormal:
                pass # Keep High Risk
            else:
                # Downgrade to Moderate Risk
                final_prob = min(final_prob, 0.54)

        if is_inconclusive:
            risk_category = "Inconclusive"
            recommendation = "Upload a better quality video including face, speech and walking."
            final_prob = None
        else:
            if final_prob < 0.35:
                risk_category = "Low Risk"
                recommendation = "Periodic screening in 12 months."
            elif 0.35 <= final_prob < 0.55:
                risk_category = "Moderate Risk"
                recommendation = "Follow-up clinical assessment recommended."
            elif 0.55 <= final_prob < 0.75:
                risk_category = "High Risk"
                recommendation = "Neurological consult and genetic counseling recommended."
            else:
                risk_category = "Very High Risk - Clinical Referral Recommended"
                recommendation = "Immediate priority clinical neurological referral recommended."

        return {
            "final_risk_score": round(final_prob, 4) if final_prob is not None else None,
            "risk_category": risk_category,
            "attention_weights": {
                "facial": round(w_facial, 4),
                "gait": round(w_gait, 4),
                "speech": round(w_speech, 4),
                "genetic": round(w_genetic, 4)
            },
            "recommendation": recommendation,
            "confidence_score": round(confidence, 4),
            "valid_modalities": valid_modalities,
            "skipped_modalities": skipped_modalities,
            "status": "inconclusive" if is_inconclusive else "success",
            "reason": inconclusive_reason if is_inconclusive else "N/A"
        }
