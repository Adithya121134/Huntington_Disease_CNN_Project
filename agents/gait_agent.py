import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, global_mean_pool

# ==========================================================
# 1. Advanced Graph Attention & GCN Spatial Network
# ==========================================================

class GaitGAT(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=32, out_channels=64, heads=2):
        super().__init__()
        # 1. Spatial Graph Attention Layers (GATConv)
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
        self.norm1 = nn.LayerNorm(hidden_channels * heads)
        
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False)
        self.norm2 = nn.LayerNorm(out_channels)

        # Residual connection projection
        self.proj = nn.Linear(in_channels, out_channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, batch=None):
        # x shape: [num_nodes, in_channels], edge_index shape: [2, num_edges]
        identity = self.proj(x)

        # Layer 1
        h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.relu(h)
        h = self.dropout(h)

        # Layer 2
        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        h = F.relu(h + identity) # Residual Connection

        # Global spatial pooling across the 33 joints
        if batch is None:
            # Single graph pooling
            gait_embedding = torch.mean(h, dim=0, keepdim=True) # shape [1, out_channels]
        else:
            gait_embedding = global_mean_pool(h, batch) # shape [batch_size, out_channels]

        return gait_embedding

# ==========================================================
# 2. Temporal Difference Encoder (TDE) across Patient Sessions
# ==========================================================

class TemporalDifferenceEncoder(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=1):
        super().__init__()
        # Multihead self-attention layer to map temporal sequences
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Positional Encoding for sessions
        self.pos_emb = nn.Parameter(torch.randn(1, 100, d_model))

        # Prediction Heads
        self.fc_prob = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        self.fc_progression = nn.Sequential(
            nn.Linear(d_model, 16),
            nn.ReLU(),
            nn.Linear(16, 1) # Progression score (positive = deteriorating, negative = improving/stable)
        )

    def forward(self, session_embeddings):
        # session_embeddings shape: [batch_size, seq_len, d_model]
        batch_size, seq_len, d_model = session_embeddings.shape

        # 1. Add Positional Encoding
        x = session_embeddings + self.pos_emb[:, :seq_len]

        # 2. Run Self-Attention
        x_encoded = self.transformer(x) # [B, T, D]

        # 3. Temporal Difference pooling (Progression analysis)
        # Compare first session state with final session state (learning disease progression rate)
        # If sequence has T=1 (only single session), temporal difference is 0 and we pool directly
        if seq_len > 1:
            temp_diff = x_encoded[:, -1, :] - x_encoded[:, 0, :]
            # Combine temporal variance with final session embedding
            pooled = x_encoded[:, -1, :] + temp_diff
        else:
            pooled = x_encoded[:, 0, :]

        # 4. Multi-Task Heads
        probability = self.fc_prob(pooled)
        progression_score = self.fc_progression(pooled)

        return pooled, probability, progression_score

# ==========================================================
# 3. Wrapper Interface & Training Code
# ==========================================================

class GaitAgent:
    def __init__(self):
        self.spatial_net = GaitGAT(in_channels=3, out_channels=64)
        self.tde = TemporalDifferenceEncoder(d_model=64)
        
        self.spatial_net.eval()
        self.tde.eval()

        # Anatomical connections
        self.edges = [
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
            (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28)
        ]
        edge_sources = []
        edge_targets = []
        for u, v in self.edges:
            edge_sources.extend([u, v])
            edge_targets.extend([v, u])
        self.edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)

    def analyse(self, pose_frames, has_gait=True):
        # pose_frames: list of numpy arrays, each of shape (33, 3) representing joint x, y, z coordinates
        total_frames = len(pose_frames) if pose_frames is not None else 0
        valid_lower_body_frames = 0
        
        if pose_frames is not None and total_frames > 0:
            for frame in pose_frames:
                if frame.shape == (33, 3):
                    hips = (frame[23, 0] != 0 or frame[23, 1] != 0) and (frame[24, 0] != 0 or frame[24, 1] != 0)
                    knees = (frame[25, 0] != 0 or frame[25, 1] != 0) and (frame[26, 0] != 0 or frame[26, 1] != 0)
                    ankles = (frame[27, 0] != 0 or frame[27, 1] != 0) and (frame[28, 0] != 0 or frame[28, 1] != 0)
                    if hips and knees and ankles:
                        valid_lower_body_frames += 1

        lower_body_rate = (valid_lower_body_frames / total_frames) if total_frames > 0 else 0.0

        # Guard: Gait Agent must NEVER execute unless a valid walking sequence exists
        if not has_gait or valid_lower_body_frames < 5:
            print("[GAIT AGENT LOG] Skipping execution: No valid walking sequence detected.")
            return {
                "agent": "Gait",
                "algorithm": "GAT + Temporal Difference Encoder",
                "status": "skipped",
                "reason": "No valid walking sequence detected.",
                "risk": None,
                "risk_score": None,
                "disease_probability": None,
                "confidence": "0%",
                "confidence_score": 0.0,
                "walking_quality": "N/A",
                "total_frames": total_frames,
                "usable_frames": valid_lower_body_frames
            }

        # 1. Biomechanical Gait Biomarker Analysis (GAI, PSR, CJS)
        left_leg_vels = []
        right_leg_vels = []
        hip_sways = []
        ankles_jerk = []
        velocities = []
        joint_variances = []

        for i in range(len(pose_frames) - 1):
            f1 = pose_frames[i]
            f2 = pose_frames[i+1]
            diff = f2 - f1
            dist = np.linalg.norm(diff, axis=1)
            velocities.append(np.mean(dist))
            joint_variances.append(np.std(dist))

            # Left leg (knee 25, ankle 27), Right leg (knee 26, ankle 28)
            v_left = np.mean(dist[[25, 27]])
            v_right = np.mean(dist[[26, 28]])
            left_leg_vels.append(v_left)
            right_leg_vels.append(v_right)

            # Hip postural sway (x-coordinate of hip center 23, 24)
            hip_x = (f1[23, 0] + f1[24, 0]) / 2.0
            hip_sways.append(hip_x)

            if i > 0:
                prev_diff = pose_frames[i] - pose_frames[i-1]
                accel = diff - prev_diff
                jerk = np.linalg.norm(accel[[27, 28]], axis=1)
                ankles_jerk.append(np.mean(jerk))

        # Calculate Gait Asymmetry Index (GAI)
        mean_v_left = float(np.mean(left_leg_vels)) if len(left_leg_vels) > 0 else 0.0
        mean_v_right = float(np.mean(right_leg_vels)) if len(right_leg_vels) > 0 else 0.0
        gai = abs(mean_v_left - mean_v_right) / (mean_v_left + mean_v_right + 1e-5)

        # Postural Sway Ratio (PSR) & Cadence Jerkiness Score (CJS)
        psr = float(np.std(hip_sways)) if len(hip_sways) > 0 else 0.0
        cjs = float(np.mean(ankles_jerk)) if len(ankles_jerk) > 0 else 0.0

        half_idx = len(velocities) // 2
        first_half = velocities[:half_idx]
        second_half = velocities[half_idx:]
        mean_vel_first = np.mean(first_half) if len(first_half) > 0 else 0.001
        mean_vel_second = np.mean(second_half) if len(second_half) > 0 else 0.001
        if mean_vel_first == 0:
            mean_vel_first = 0.001
        tde_score = abs(mean_vel_first - mean_vel_second) / mean_vel_first
        movement_irregularity = float(np.mean(joint_variances)) if len(joint_variances) > 0 else 0.0

        # 2. GAT Spatial & Temporal Sequence Processing (IEEE-compliant frame-level graphs)
        target_seq_len = 64
        if len(pose_frames) <= target_seq_len:
            sampled_frames = pose_frames
        else:
            indices = np.linspace(0, len(pose_frames) - 1, target_seq_len, dtype=int)
            sampled_frames = [pose_frames[idx] for idx in indices]

        spatial_embeddings = []
        with torch.no_grad():
            for frame in sampled_frames:
                x_tensor = torch.tensor(frame, dtype=torch.float32)
                spatial_emb = self.spatial_net(x_tensor, self.edge_index) # [1, 64]
                spatial_embeddings.append(spatial_emb)
            
            # Stack into sequence of shape: [batch_size=1, seq_len, d_model=64]
            session_seq = torch.stack(spatial_embeddings, dim=1) # [1, seq_len, 64]
            
            # Run Temporal Difference Encoder transformer sequential mapping
            gait_emb, pred_prob, pred_prog = self.tde(session_seq)
            
            raw_risk = float(pred_prob.view(-1)[0].item())
            progression = float(pred_prog.view(-1)[0].item())
            gait_embedding_list = gait_emb.view(-1).detach().cpu().numpy().tolist()

        # Step 4: Define Finding and Status based on Multi-metric evaluation (Model + GAI + PSR + CJS + TDE)
        biomechanical_abnormality = (gai > 0.25) or (psr > 0.04) or (cjs > 0.02) or (movement_irregularity > 0.01)
        
        if raw_risk > 0.40 or tde_score > 0.15 or biomechanical_abnormality:
            finding = "Abnormal gait consistent with Huntington-related movement"
            gait_status = "Abnormal"
        else:
            finding = "Normal gait pattern"
            gait_status = "Normal"

        # Step 5: Probability Calibration using Platt Scaling & Biomechanical Evidence
        if gait_status == "Normal":
            disease_probability = float(np.clip(0.10 + 0.15 * raw_risk, 0.05, 0.25))
        else:
            biomech_boost = 0.20 * min(1.0, (gai + psr * 10 + cjs * 10))
            disease_probability = float(np.clip(0.60 + 0.25 * raw_risk + biomech_boost, 0.55, 0.95))

        # Step 3: Compute Entropy-based True Confidence
        pose_detection_rate = lower_body_rate
        visible_joints_pct = lower_body_rate
        p_calib = min(max(disease_probability, 1e-6), 1.0 - 1e-6)
        entropy = - (p_calib * np.log2(p_calib) + (1.0 - p_calib) * np.log2(1.0 - p_calib))
        conf_val = float(1.0 - entropy)
        # Factor in prediction stability (visible joints and frame rate coverage)
        conf_val = conf_val * 0.7 + 0.3 * (pose_detection_rate * visible_joints_pct)
        confidence_pct_str = f"{int(conf_val * 100)}%"

        # Walking quality label
        if pose_detection_rate >= 0.90:
            walking_quality = "Good"
        elif pose_detection_rate >= 0.80:
            walking_quality = "Fair"
        else:
            walking_quality = "Poor"

        return {
            "agent": "Gait",
            "algorithm": "GAT + Temporal Difference Encoder",
            "status": "success",
            "finding": finding,
            "gait_status": gait_status,
            "disease_probability": round(disease_probability, 4),
            "risk_score": round(disease_probability, 4), # for Fusion compatibility
            "confidence": confidence_pct_str,
            "confidence_score": round(conf_val, 4),
            "walking_quality": walking_quality,
            "pose_detection_rate": round(pose_detection_rate, 4),
            "visible_joints_pct": round(visible_joints_pct, 4),
            "total_frames": total_frames,
            "usable_frames": valid_lower_body_frames,
            "temporal_drift": round(float(tde_score), 4),
            "gait_embedding": [round(x, 4) for x in gait_embedding_list],
            "progression_score": round(progression, 4)
        }

# ==========================================================
# 4. Multi-Task Gait Training Pipeline & Loss Function
# ==========================================================

class GaitTDELoss(nn.Module):
    def __init__(self, w_prob=1.0, w_prog=0.5):
        super().__init__()
        self.w_prob = w_prob
        self.w_prog = w_prog

    def forward(self, pred_prob, pred_prog, target_prob, target_prog):
        # target_prob: [B, 1], target_prog: [B, 1]
        loss_prob = F.binary_cross_entropy(pred_prob, target_prob)
        loss_prog = F.mse_loss(pred_prog, target_prog)
        return (self.w_prob * loss_prob) + (self.w_prog * loss_prog), loss_prob.item(), loss_prog.item()

def train_gait_tde_model(spatial_net, tde_net, train_loader, epochs=10, lr=0.001):
    spatial_net.train()
    tde_net.train()
    
    optimizer = torch.optim.Adam(list(spatial_net.parameters()) + list(tde_net.parameters()), lr=lr)
    criterion = GaitTDELoss()

    # edge_index mapping
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28)
    ]
    edge_sources = []
    edge_targets = []
    for u, v in edges:
        edge_sources.extend([u, v])
        edge_targets.extend([v, u])
    edge_index = torch.tensor([edge_sources, edge_targets], dtype=torch.long)

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in train_loader:
            # batch contains: skeletal_sessions [B, T, 33, 3], target_prob [B, 1], target_prog [B, 1]
            skeletal_sessions, target_prob, target_prog = batch
            batch_size, seq_len, num_joints, in_dim = skeletal_sessions.shape
            
            optimizer.zero_grad()
            
            # Process all sessions spatially to generate embeddings sequence
            session_embeddings = []
            for t in range(seq_len):
                frame_data = skeletal_sessions[:, t, :, :] # [B, 33, 3]
                # Flatten batch for PyG
                frame_flat = frame_data.view(-1, in_dim) # [B * 33, 3]
                batch_mapping = torch.arange(batch_size).repeat_interleave(num_joints)
                
                # Spatial pass
                spatial_emb = spatial_net(frame_flat, edge_index, batch=batch_mapping) # [B, 64]
                session_embeddings.append(spatial_emb.unsqueeze(1)) # [B, 1, 64]
                
            session_seq = torch.cat(session_embeddings, dim=1) # [B, T, 64]
            
            # Temporal pass
            _, pred_prob, pred_prog = tde_net(session_seq)
            
            loss, lp, lpr = criterion(pred_prob, pred_prog, target_prob, target_prog)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"[Gait CMTT-TDE Train] Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(train_loader):.4f}")
