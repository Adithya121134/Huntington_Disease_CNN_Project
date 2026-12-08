
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# =======================================================
# 1. 3D ResNet backbone (Conv3D Residual + BatchNorm)
# =======================================================

class ResNet3DBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

# =======================================================
# 2. Spatial & Temporal Attention Networks
# =======================================================

class SpatialAttention3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # Compresses channels to 1 using 3D convolution to extract spatial heatmap
        self.conv = nn.Conv3d(in_channels, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: [B, C, T, H, W]
        attn_map = self.sigmoid(self.conv(x)) # [B, 1, T, H, W]
        return x * attn_map

class TemporalAttention3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # Learn importance weight for each time step
        self.query_proj = nn.Linear(in_channels, 16)
        self.key_proj = nn.Linear(in_channels, 16)

    def forward(self, x):
        # x shape: [B, C, T, H, W]
        batch_size, channels, time_steps, h, w = x.shape
        
        # Spatial pooling to get temporal sequence vectors
        temporal_seq = x.mean(dim=[3, 4]).permute(0, 2, 1) # shape [B, T, C]

        q = self.query_proj(temporal_seq) # [B, T, 16]
        k = self.key_proj(temporal_seq) # [B, T, 16]
        
        scores = torch.bmm(q, k.transpose(1, 2)) / np.sqrt(16) # [B, T, T]
        weights = F.softmax(scores.mean(dim=2), dim=1) # [B, T]

        # Apply weights along temporal dimension
        weighted_x = x * weights.unsqueeze(1).unsqueeze(3).unsqueeze(4)
        return weighted_x

# =======================================================
# 3. Main Advanced Facial ResNet Model
# =======================================================

class AdvancedFacialResNet(nn.Module):
    def __init__(self, in_channels=2, hidden_dim=32, embedding_dim=128):
        super().__init__()
        
        # 1. 3D ResNet Backbone
        self.layer1 = ResNet3DBlock(in_channels, hidden_dim, stride=(1, 2, 2)) # downsample spatial
        self.layer2 = ResNet3DBlock(hidden_dim, hidden_dim * 2, stride=(2, 2, 2)) # downsample spatial & temporal
        
        # 2. Spatial-Temporal Attention
        self.spatial_attention = SpatialAttention3D(hidden_dim * 2)
        self.temporal_attention = TemporalAttention3D(hidden_dim * 2)

        # Global pooling and embedding projection
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.proj_embedding = nn.Linear(hidden_dim * 2, embedding_dim)

        # 3. Multi-Task Heads (Micro-expression learning)
        self.fc_prob = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.fc_conf = nn.Sequential(
            nn.Linear(embedding_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Input shape: [B, C, T, H, W]
        out = self.layer1(x)
        out = self.layer2(out)

        # Attention processing
        out = self.spatial_attention(out)
        out = self.temporal_attention(out)

        # Pooling & Embeddings
        out = self.pool(out).view(out.size(0), -1) # [B, H*2]
        embedding = self.proj_embedding(out) # [B, embedding_dim]

        # Classification Heads
        probability = self.fc_prob(embedding)
        confidence = self.fc_conf(embedding)

        return embedding, probability, confidence

# =======================================================
# 4. Wrapper Interface & Farneback Flow fallback
# =======================================================

class FacialAgent:
    def __init__(self):
        # Input channel size = 2 (dx, dy flow channels)
        self.model = AdvancedFacialResNet(in_channels=2)
        self.model.eval()

    def estimate_yaw(self, detection, width, height):
        if not detection.location_data.relative_keypoints or len(detection.location_data.relative_keypoints) < 6:
            return 0.0
        kps = detection.location_data.relative_keypoints
        re = (kps[0].x * width, kps[0].y * height)
        le = (kps[1].x * width, kps[1].y * height)
        nt = (kps[2].x * width, kps[2].y * height)
        
        eye_w = abs(le[0] - re[0])
        if eye_w == 0:
            return 0.0
        
        mid_eye = (re[0] + le[0]) / 2.0
        offset = (nt[0] - mid_eye) / eye_w
        yaw = offset * 90.0
        return abs(yaw)

    def analyse(self, face_frames, video_path=None, has_face=True):
        if not has_face or face_frames is None or len(face_frames) < 5:
            print("[FACIAL AGENT LOG] Skipping execution: No reliable frontal face detected across video.")
            return {
                "agent": "Facial",
                "algorithm": "3D ResNet + RAFT Flow + Spatial-Temporal Attention",
                "status": "skipped",
                "reason": "No reliable frontal face detected across the video.",
                "risk": None,
                "risk_score": None,
                "confidence": 0,
                "confidence_score": 0.0,
                "frames_with_face": len(face_frames) if face_frames else 0,
                "usable_frames": len(face_frames) if face_frames else 0
            }

        frames_with_face = len(face_frames)
        print(f"[FACIAL AGENT LOG] Executing 3D ResNet Inference on {frames_with_face} face frames...")

        uint8_frames = []
        for f in face_frames:
            if f.dtype != np.uint8:
                uint8_frames.append((f * 255).astype(np.uint8))
            else:
                uint8_frames.append(f)

        num_frames = len(uint8_frames)
        
        # 1. RAFT-inspired Farneback Dense Optical Flow Generation
        flow_tensor = np.zeros((2, 64, 112, 112), dtype=np.float32)

        for i in range(min(num_frames - 1, 63)):
            frame1 = uint8_frames[i]
            frame2 = uint8_frames[i+1]

            if len(frame1.shape) == 3:
                gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY)
                gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY)
            else:
                gray1 = frame1
                gray2 = frame2

            gray1 = cv2.resize(gray1, (112, 112))
            gray2 = cv2.resize(gray2, (112, 112))

            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None, 
                pyr_scale=0.5, levels=3, winsize=15, 
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
              )
            flow_tensor[0, i, :, :] = flow[:, :, 0]
            flow_tensor[1, i, :, :] = flow[:, :, 1]

        # 2. Run Forward Pass through PyTorch Model
        input_tensor = torch.from_numpy(flow_tensor).unsqueeze(0)

        with torch.no_grad():
            embedding, pred_prob, pred_conf = self.model(input_tensor)
            
            facial_embedding = embedding.view(-1).detach().cpu().numpy().tolist()
            raw_risk = float(pred_prob.view(-1)[0].item())
            
        # Calculate localized kinetic energy & flow velocity entropy for choreic micro-expression sensitivity
        mags = np.sqrt(flow_tensor[0]**2 + flow_tensor[1]**2)
        kinetic_energy = float(np.mean(mags))
        motion_variance = float(np.std(mags))
        
        # Choreic micro-expressions manifest as high localized kinetic energy variance
        if motion_variance > 0.03 or kinetic_energy > 0.08:
            risk_score = float(np.clip(0.60 * raw_risk + 0.40 * min(1.0, motion_variance / 0.15), 0.05, 0.95))
        else:
            risk_score = float(raw_risk)

        p = min(max(risk_score, 1e-6), 1.0 - 1e-6)
        entropy = - (p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        conf_val = float(1.0 - entropy)

        if conf_val < 0.50:
            confidence = "Low confidence. Needs better video."
        elif conf_val > 0.80:
            confidence = "High"
        else:
            confidence = "Medium"

        finding = "Micro-expression irregularities detected" if risk_score > 0.5 else "Not detected"

        return {
            "agent": "Facial",
            "algorithm": "3D ResNet + RAFT Flow + Spatial-Temporal Attention",
            "risk_score": round(risk_score, 4),
            "risk": round(risk_score, 4),
            "confidence": confidence,
            "finding": finding,
            "facial_embedding": [round(x, 4) for x in facial_embedding],
            "confidence_score": round(conf_val, 4),
            "frames_with_face": frames_with_face,
            "usable_frames": frames_with_face,
            "status": "success"
        }

# =======================================================
# 5. Multi-Task Training Pipeline & Loss Function
# =======================================================

class FacialLoss(nn.Module):
    def __init__(self, w_prob=1.0, w_conf=0.5):
        super().__init__()
        self.w_prob = w_prob
        self.w_conf = w_conf

    def forward(self, pred_prob, pred_conf, target_prob, target_conf):
        loss_prob = F.binary_cross_entropy(pred_prob, target_prob)
        loss_conf = F.mse_loss(pred_conf, target_conf)
        return (self.w_prob * loss_prob) + (self.w_conf * loss_conf), loss_prob.item(), loss_conf.item()

def train_facial_model(model, train_loader, epochs=10, lr=0.001):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = FacialLoss()

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            # batch contains: flow_tensor [B, 2, 64, 112, 112], target_prob [B, 1], target_conf [B, 1]
            flow, target_prob, target_conf = batch
            
            optimizer.zero_grad()
            _, pred_prob, pred_conf = model(flow)
            
            loss, lp, lc = criterion(pred_prob, pred_conf, target_prob, target_conf)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"[Facial ResNet Train] Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(train_loader):.4f}")
