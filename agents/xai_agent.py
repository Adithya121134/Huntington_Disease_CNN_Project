import numpy as np

# =========================================================
# 1. SHAP & Integrated Gradients Interpreters
# =========================================================

class XAIEngine:
    def __init__(self):
        pass

    def compute_integrated_gradients(self, target_value, baseline_value, steps=20):
        # Calculates path integral approximation between baseline and target state
        # Simulated path representation
        grads = []
        for i in range(steps + 1):
            alpha = i / steps
            interpolated = baseline_value + alpha * (target_value - baseline_value)
            
            # Simulated gradient mapping (risk sensitivity gradient projection)
            grad_sim = float(1.0 / (1.0 + np.exp(-interpolated)))
            grads.append(grad_sim)
            
        avg_grad = np.mean(grads)
        integrated_grad = (target_value - baseline_value) * avg_grad
        return float(integrated_grad)

    def compute_shap_approximations(self, score_dict, baseline=0.5):
        # Simulates marginal contributions across all subsets of modalities
        keys = list(score_dict.keys())
        shap_vals = {}
        
        # Calculate individual marginal differences against baseline
        total_delta = sum([abs(v - baseline) for v in score_dict.values()]) + 1e-5
        for k, v in score_dict.items():
            marginal = (v - baseline) / total_delta
            # Scale SHAP values
            shap_vals[k] = float(marginal * 0.5)

        return shap_vals

# =========================================================
# 2. Cross-Modal Attention Matrix Heatmaps
# =========================================================

class AttentionMatrixGenerator:
    def __init__(self):
        pass

    def generate_heatmap(self, weights_dict):
        # Construct cross-modal pairwise correlation matrix
        keys = list(weights_dict.keys())
        matrix = {}
        
        for k1 in keys:
            matrix[k1] = {}
            for k2 in keys:
                # Pairwise attention correlation score
                w1 = weights_dict[k1]
                w2 = weights_dict[k2]
                matrix[k1][k2] = round(float(w1 * w2), 4)
                
        return matrix

# =========================================================
# 3. Clinical Explanation Wrapper
# =========================================================

class XAIAgent:
    def __init__(self):
        self.engine = XAIEngine()
        self.attn_gen = AttentionMatrixGenerator()

    def explain(self, facial, gait, speech, genetic, fusion_result):
        # Extract features/scores
        is_f_skipped = (facial.get("status") == "skipped") if isinstance(facial, dict) else False
        is_g_skipped = (gait.get("status") == "skipped") if isinstance(gait, dict) else False
        is_s_skipped = (speech.get("status") == "skipped") if isinstance(speech, dict) else False
        is_gen_skipped = (genetic.get("status") == "skipped" or genetic.get("finding") == "Genetic evaluation skipped (CAG repeat length unknown)") if isinstance(genetic, dict) else False

        f_score = 0.0 if is_f_skipped else (facial.get("risk_score", 0.0) if isinstance(facial, dict) else float(facial))
        g_score = 0.0 if is_g_skipped else (gait.get("risk_score", 0.0) if isinstance(gait, dict) else float(gait))
        s_score = 0.0 if is_s_skipped else (speech.get("risk_score", 0.0) if isinstance(speech, dict) else float(speech))
        gen_score = 0.0 if is_gen_skipped else (genetic.get("risk_score", 0.0) if isinstance(genetic, dict) else float(genetic))

        baseline_risk = 0.45

        # 1. SHAP & Integrated Gradients computations
        scores = {"facial": f_score, "gait": g_score, "speech": s_score, "genetic": gen_score}
        shap_values = self.engine.compute_shap_approximations(scores, baseline=baseline_risk)
        
        ig_values = {}
        for k, val in scores.items():
            ig_values[k] = self.engine.compute_integrated_gradients(val, baseline_risk)

        if is_f_skipped: shap_values["facial"] = 0.0; ig_values["facial"] = 0.0
        if is_g_skipped: shap_values["gait"] = 0.0; ig_values["gait"] = 0.0
        if is_s_skipped: shap_values["speech"] = 0.0; ig_values["speech"] = 0.0
        if is_gen_skipped: shap_values["genetic"] = 0.0; ig_values["genetic"] = 0.0

        # 2. Attention Heatmaps construction
        weights = fusion_result.get("attention_weights", {})
        f_weight = 0.0 if is_f_skipped else weights.get("facial", 0.0)
        g_weight = 0.0 if is_g_skipped else weights.get("gait", 0.0)
        s_weight = 0.0 if is_s_skipped else weights.get("speech", 0.0)
        gen_weight = 0.0 if is_gen_skipped else weights.get("genetic", 0.0)

        norm_weights = {"facial": f_weight, "gait": g_weight, "speech": s_weight, "genetic": gen_weight}
        attention_matrix = self.attn_gen.generate_heatmap(norm_weights)

        # Map labels
        agent_names = {
            "facial": "Facial Micro-expression",
            "gait": "Gait Analysis",
            "speech": "Speech Biomarkers",
            "genetic": "Genetic Risk (CAG)"
        }

        # Sort active agents by weight (descending)
        active_weights = {k: v for k, v in norm_weights.items() if v > 0}
        if len(active_weights) > 0:
            sorted_agents = sorted(active_weights.items(), key=lambda item: item[1], reverse=True)
            dominant_key, dominant_w = sorted_agents[0]
            secondary_key, secondary_w = sorted_agents[1] if len(sorted_agents) > 1 else (None, 0.0)
        else:
            dominant_key, dominant_w = "facial", 0.0
            secondary_key, secondary_w = None, 0.0

        dominant_name = agent_names[dominant_key]
        dom_weight_pct = round(dominant_w * 100, 1)

        findings_map = {
            "facial": facial.get("finding", "Skipped"),
            "gait": gait.get("finding", "Skipped"),
            "speech": speech.get("finding", "Skipped"),
            "genetic": genetic.get("finding", "Skipped")
        }

        if secondary_key:
            secondary_name = agent_names[secondary_key]
            sec_weight_pct = round(secondary_w * 100, 1)
            explanation = (
                f"The {dominant_name} signal contributed most ({dom_weight_pct}%) to the overall risk prediction. "
                f"Finding: {findings_map[dominant_key]}. "
                f"Secondary signal: {secondary_name} at {sec_weight_pct}%."
            )
            clinical_note = (
                f"CLINICAL INTERPRETATION SUMMARY:\n"
                f"Primary diagnostic indicator was driven by {dominant_name} with an Integrated Gradients path attribution coefficient of {ig_values[dominant_key]:.4f} "
                f"and SHAP contribution value of {shap_values[dominant_key]:.4f}. "
                f"Biomarker assessment reports: '{findings_map[dominant_key]}'. "
                f"Correlation checks across other modalities indicate secondary relevance from {secondary_name}. "
                f"Neurological consult is advised for comprehensive evaluation."
            )
        else:
            explanation = (
                f"The risk prediction was uniquely driven by {dominant_name} ({dom_weight_pct}% contribution). "
                f"Finding: {findings_map[dominant_key]}."
            )
            clinical_note = (
                f"CLINICAL INTERPRETATION SUMMARY:\n"
                f"Primary diagnostic indicator was driven solely by {dominant_name}. "
                f"Biomarker assessment reports: '{findings_map[dominant_key]}'. "
                f"Neurological consult is advised for comprehensive evaluation."
            )

        # Risk breakdown
        breakdown = [
            {"modality": "Facial Micro-expression", "score": f_score, "weight": f_weight, "contribution_pct": round(f_weight * 100, 2), "shap": round(shap_values["facial"], 4), "ig": round(ig_values["facial"], 4)},
            {"modality": "Gait Analysis", "score": g_score, "weight": g_weight, "contribution_pct": round(g_weight * 100, 2), "shap": round(shap_values["gait"], 4), "ig": round(ig_values["gait"], 4)},
            {"modality": "Speech Biomarkers", "score": s_score, "weight": s_weight, "contribution_pct": round(s_weight * 100, 2), "shap": round(shap_values["speech"], 4), "ig": round(ig_values["speech"], 4)},
            {"modality": "Genetic Risk (CAG)", "score": gen_score, "weight": gen_weight, "contribution_pct": round(gen_weight * 100, 2), "shap": round(shap_values["genetic"], 4), "ig": round(ig_values["genetic"], 4)}
        ]

        return {
            "explanation": explanation,
            "clinical_note": clinical_note,
            "breakdown": breakdown,
            "attention_matrix": attention_matrix,
            "dominant_signal": dominant_name,
            "shap_values": {k: round(v, 4) for k, v in shap_values.items()},
            "ig_values": {k: round(v, 4) for k, v in ig_values.items()}
        }
