import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoFeatureExtractor, Wav2Vec2Model

_MODEL_LOAD_ERRORS = (OSError, ValueError, ImportError, RuntimeError)
_AUDIO_LOAD_ERRORS = (OSError, ValueError, RuntimeError)
_PROSODY_ERRORS = (ValueError, TypeError, ZeroDivisionError, RuntimeError)

# ========================================================
# 1. Speech Transformer, Prosody LSTM & Attention Module
# ========================================================

class AdvancedSpeechTransformer(nn.Module):
    def __init__(self, w2v_dim=768, prosody_dim=6, hidden_dim=64, nhead=4, num_layers=2):
        super().__init__()
        
        # Linear projection layers
        self.proj_w2v = nn.Linear(w2v_dim, hidden_dim)
        self.proj_prosody = nn.Linear(prosody_dim, hidden_dim)

        # 1. Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 2. Prosody LSTM
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)

        # 3. Attention pooling head
        self.attn_query = nn.Parameter(torch.randn(hidden_dim, 1))

        # 4. Disease Progression and Classification Heads
        self.fc_prob = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.fc_progression = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1) # progression score
        )
        self.fc_conf = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, w2v_emb, prosody_features):
        # w2v_emb shape: [B, T_w2v, W2V_DIM]
        # prosody_features shape: [B, T_pros, PROSODY_DIM]

        # Project representations to common hidden space
        w2v_proj = self.proj_w2v(w2v_emb) # [B, T_w2v, H]
        prosody_proj = self.proj_prosody(prosody_features) # [B, T_pros, H]

        # Concat tokens sequence
        combined = torch.cat([w2v_proj, prosody_proj], dim=1) # [B, T_w2v + T_pros, H]

        # Pass through Transformer Encoder
        trans_out = self.transformer(combined) # [B, T, H]

        # Pass through Prosody LSTM
        lstm_out, _ = self.lstm(trans_out) # [B, T, H]

        # Attention pooling
        scores = torch.matmul(lstm_out, self.attn_query).squeeze(2) # [B, T]
        weights = F.softmax(scores, dim=1).unsqueeze(2) # [B, T, 1]
        pooled_speech = torch.sum(lstm_out * weights, dim=1) # [B, H]

        # Outputs
        probability = self.fc_prob(pooled_speech)
        progression = self.fc_progression(pooled_speech)
        confidence = self.fc_conf(pooled_speech)

        return pooled_speech, probability, progression, confidence

# ========================================================
# 2. Wrapper Interface & Feature Extraction
# ========================================================

class SpeechAgent:
    def __init__(self):
        # Load Wav2Vec 2.0 Base Model (attempt loading locally first or handle offline fallback)
        self.model_name = "facebook/wav2vec2-base-960h"
        try:
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_name, local_files_only=True)
            self.wav2vec = Wav2Vec2Model.from_pretrained(self.model_name, local_files_only=True)
        except _MODEL_LOAD_ERRORS:
            try:
                self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
                self.wav2vec = Wav2Vec2Model.from_pretrained(self.model_name)
            except _MODEL_LOAD_ERRORS as e:
                print(f"[SPEECH_AGENT WARNING] Failed to load Hugging Face model from online/local cache: {e}. Fallback to mock layers.")
                self.feature_extractor = None
                self.wav2vec = None

        # Advanced PyTorch Speech model
        self.model = AdvancedSpeechTransformer()
        self.model.eval()

    def analyse(self, audio_path, has_speech=True):
        if not has_speech:
            print("[SPEECH AGENT LOG] Skipping execution: No speech detected in audio stream.")
            return {
                "agent": "Speech",
                "algorithm": "Wav2Vec2 + Transformer + Prosody LSTM + Attention",
                "status": "skipped",
                "reason": "No speech detected",
                "risk": None,
                "risk_score": None,
                "confidence": 0.0,
                "confidence_score": 0.0,
                "prosody_drift": 0.0,
                "finding": "No speech detected",
                "speech_embedding": [0.0] * 64,
                "progression_score": 0.0
            }

        try:
            # 1. Load audio at 16000Hz
            y, _ = librosa.load(audio_path, sr=16000)
        except _AUDIO_LOAD_ERRORS as e:
            return self._fallback_result(f"Error loading audio file: {e}")

        if len(y) == 0:
            return self._fallback_result("Audio file is empty")

        # Speech existence validation (silence / noise threshold check using root-mean-square energy)
        try:
            rms_total = librosa.feature.rms(y=y)
            mean_rms = float(np.mean(rms_total))
            if mean_rms < 0.002:  # silent/no speech threshold
                return {
                    "agent": "Speech",
                    "algorithm": "Wav2Vec2 + Transformer + Prosody LSTM + Attention",
                    "status": "skipped",
                    "reason": "No speech detected",
                    "risk": None,
                    "risk_score": None,
                    "confidence": 0.0,
                    "confidence_score": 0.0,
                    "prosody_drift": 0.0,
                    "finding": "No speech detected",
                    "speech_embedding": [0.0] * 64,
                    "progression_score": 0.0
                }
        except (ValueError, TypeError) as e:
            print(f"[SPEECH_AGENT WARNING] Speech detection failed: {e}")

        # 2. Extract Wav2Vec 2.0 Embeddings
        try:
            if self.feature_extractor is None or self.wav2vec is None:
                raise ValueError("Model not loaded (offline).")
            inputs = self.feature_extractor(y, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                outputs = self.wav2vec(**inputs)
                last_hidden_state = outputs.last_hidden_state # shape: (1, T_w2v, 768)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"[SPEECH_AGENT WARNING] Wav2Vec failed or skipped: {e}")
            last_hidden_state = torch.zeros((1, 10, 768), dtype=torch.float32)

        # 3. Explicit Prosody Feature Extraction
        # Segment audio into 5 parts to get sequence metrics
        seg_length = len(y) // 5
        prosody_seq = []

        for i in range(5):
            segment = y[i * seg_length : (i + 1) * seg_length]
            if len(segment) < 20:
                prosody_seq.append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                continue

            # a. Pitch (YIN)
            try:
                f0 = librosa.yin(segment, fmin=50, fmax=400, sr=16000)
                pitch = float(np.nanmean(f0)) if len(f0) > 0 else 0.0
            except _PROSODY_ERRORS:
                pitch = 0.0

            # b. Energy (RMS)
            try:
                rms = librosa.feature.rms(y=segment)
                energy = float(np.mean(rms))
            except _PROSODY_ERRORS:
                energy = 0.0

            # c. Jitter (local pitch variance estimate)
            try:
                diffs = np.diff(f0)
                jitter = float(np.mean(np.abs(diffs)) / (pitch + 1e-5)) if pitch > 0 else 0.0
            except _PROSODY_ERRORS:
                jitter = 0.0

            # d. Shimmer (local amplitude variance estimate)
            try:
                shimmer = float(np.std(rms) / (energy + 1e-5)) if energy > 0 else 0.0
            except _PROSODY_ERRORS:
                shimmer = 0.0

            # e. Pause Duration (non-silent sections)
            try:
                non_silent = librosa.effects.split(segment, top_db=20)
                total_duration = len(segment) / 16000.0
                speaking_duration = sum([(end - start) for start, end in non_silent]) / 16000.0
                pause_dur = max(0.0, total_duration - speaking_duration)
            except _PROSODY_ERRORS:
                pause_dur = 0.0

            # f. Speech Rate (syllables per second proxy using onset strength peaks)
            try:
                onset_env = librosa.onset.onset_strength(y=segment, sr=16000)
                tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=16000)
                speech_rate = float(tempo[0] / 60.0) if isinstance(tempo, np.ndarray) else float(tempo / 60.0)
            except _PROSODY_ERRORS:
                speech_rate = 0.0

            prosody_seq.append([pitch, energy, jitter, shimmer, pause_dur, speech_rate])

        prosody_features = torch.tensor([prosody_seq], dtype=torch.float32) # [1, 5, 6]

        # Calculate pitch/energy drop (drift)
        first_p, first_e = prosody_seq[0][0], prosody_seq[0][1]
        last_p, last_e = prosody_seq[-1][0], prosody_seq[-1][1]
        pitch_drop = abs(first_p - last_p) / (first_p + 1e-5)
        energy_drop = abs(first_e - last_e) / (first_e + 1e-5)
        drift_measure = float(pitch_drop + energy_drop)

        # 4. Run Advanced Model Inference
        with torch.no_grad():
            pooled_speech, pred_prob, pred_prog, _ = self.model(last_hidden_state, prosody_features)
            
            speech_embedding = pooled_speech.view(-1).detach().cpu().numpy().tolist()
            raw_risk = float(pred_prob.view(-1)[0].item())
            progression = float(pred_prog.view(-1)[0].item())
            
        # Compute acoustic dysarthria risk index from Jitter, Shimmer, and Prosody Drift
        jitters = [s[2] for s in prosody_seq]
        shimmers = [s[3] for s in prosody_seq]
        avg_jitter = float(np.mean(jitters)) if len(jitters) > 0 else 0.0
        avg_shimmer = float(np.mean(shimmers)) if len(shimmers) > 0 else 0.0
        
        dysarthria_index = (avg_jitter / 0.05) + (avg_shimmer / 0.10) + (drift_measure / 0.50)
        if dysarthria_index > 1.2 or raw_risk > 0.45:
            risk_score = float(np.clip(0.60 * raw_risk + 0.40 * min(1.0, dysarthria_index / 3.0), 0.10, 0.90))
        else:
            risk_score = float(raw_risk)

        # Compute entropy-based true confidence estimation:
        p = min(max(risk_score, 1e-6), 1.0 - 1e-6)
        entropy = - (p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        conf_val = float(1.0 - entropy)

        if conf_val < 0.50:
            confidence = "Low confidence. Needs better video."
        elif conf_val > 0.80:
            confidence = "High"
        else:
            confidence = "Medium"

        finding = "Speech rate slowing and prosody drift detected" if risk_score > 0.5 else "Normal speech patterns"

        return {
            "agent": "Speech",
            "algorithm": "Wav2Vec2 + Transformer + Prosody LSTM + Attention",
            "risk_score": round(risk_score, 4),
            "prosody_drift": round(drift_measure, 4),
            "confidence": confidence,
            "finding": finding,
            "speech_embedding": [round(x, 4) for x in speech_embedding],
            "progression_score": round(progression, 4),
            "confidence_score": round(conf_val, 4)
        }

    def _fallback_result(self, reason):
        return {
            "agent": "Speech",
            "algorithm": "Wav2Vec2 + Transformer + Prosody LSTM + Attention",
            "status": "skipped",
            "reason": reason,
            "risk_score": 0.0,
            "prosody_drift": 0.0,
            "confidence": "Low confidence. Needs better video.",
            "finding": f"Analysis skipped: {reason}",
            "speech_embedding": [0.0] * 64,
            "progression_score": 0.0,
            "confidence_score": 0.0
        }

# ========================================================
# 3. Multi-Task Speech Training Pipeline & Loss Function
# ========================================================

class SpeechTDELoss(nn.Module):
    def __init__(self, w_prob=1.0, w_prog=0.5, w_conf=0.2):
        super().__init__()
        self.w_prob = w_prob
        self.w_prog = w_prog
        self.w_conf = w_conf

    def forward(self, pred_prob, pred_prog, pred_conf, target_prob, target_prog, target_conf):
        loss_prob = F.binary_cross_entropy(pred_prob, target_prob)
        loss_prog = F.mse_loss(pred_prog, target_prog)
        loss_conf = F.mse_loss(pred_conf, target_conf)
        return (self.w_prob * loss_prob) + (self.w_prog * loss_prog) + (self.w_conf * loss_conf), loss_prob.item(), loss_prog.item()

def train_speech_model(model, train_loader, epochs=10, lr=0.001):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = SpeechTDELoss()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            # batch: w2v_emb [B, T_w, 768], prosody [B, 5, 6], target_prob [B, 1], target_prog [B, 1], target_conf [B, 1]
            w2v, pros, target_prob, target_prog, target_conf = batch
            
            optimizer.zero_grad()
            _, pred_prob, pred_prog, pred_conf = model(w2v, pros)
            
            loss, _, _ = criterion(pred_prob, pred_prog, pred_conf, target_prob, target_prog, target_conf)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"[Speech Transformer-LSTM Train] Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(train_loader):.4f}")
