"""Burst grouping (EXIF time + CLIP visual similarity) and composite culling decision engine."""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .config import CullingConfig


def group_bursts(
    timestamps: List[float],
    embeddings: np.ndarray,
    config: CullingConfig,
) -> List[List[int]]:
    """
    Group photos into burst/similar-shot clusters.
    Input items are assumed sorted by timestamp (or we sort internally and map back to indices).
    Returns list of groups, where each group is a list of original indices sorted by timestamp.
    """
    n = len(timestamps)
    if n == 0:
        return []

    order = sorted(range(n), key=lambda i: timestamps[i])
    groups: List[List[int]] = [[order[0]]]

    for idx in order[1:]:
        current_group = groups[-1]
        prev_idx = current_group[-1]
        anchor_idx = current_group[0]

        dt_prev = abs(timestamps[idx] - timestamps[prev_idx])
        dt_anchor = abs(timestamps[idx] - timestamps[anchor_idx])

        sim_prev = float(np.dot(embeddings[idx], embeddings[prev_idx]))
        sim_anchor = float(np.dot(embeddings[idx], embeddings[anchor_idx]))
        sim = max(sim_prev, sim_anchor)

        same_burst = False
        if dt_prev <= config.burst_max_seconds and sim >= config.burst_similarity_threshold:
            same_burst = True
        elif (
            dt_prev <= config.burst_extended_seconds
            and dt_anchor <= config.burst_extended_seconds * 2.5
            and sim >= config.burst_high_similarity_threshold
        ):
            same_burst = True

        if same_burst:
            current_group.append(idx)
        else:
            groups.append([idx])

    return groups


def compute_composite_score(
    sharpness_score: float,
    face_score: float | None,
    aesthetic_score: float,
    exposure_score: float,
    config: CullingConfig,
) -> float:
    """Weighted overall quality score (0-100), redistributing face weight when no face exists."""
    w_s = config.weight_sharpness
    w_f = config.weight_face
    w_a = config.weight_aesthetic
    w_e = config.weight_exposure

    if face_score is None:
        # No faces in frame (landscape, architecture, detail): redistribute face weight
        total_non_face = w_s + w_a + w_e
        if total_non_face <= 0:
            return round(aesthetic_score, 1)
        score = (
            sharpness_score * (w_s / total_non_face)
            + aesthetic_score * (w_a / total_non_face)
            + exposure_score * (w_e / total_non_face)
        )
    else:
        total = w_s + w_f + w_a + w_e
        score = (
            sharpness_score * (w_s / total)
            + face_score * (w_f / total)
            + aesthetic_score * (w_a / total)
            + exposure_score * (w_e / total)
        )

    return round(float(np.clip(score, 0.0, 100.0)), 1)


def assign_culling_decisions(
    records: List[Dict],
    embeddings: np.ndarray,
    config: CullingConfig,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Compute composite scores, group bursts, pick best shot per group,
    and assign Lightroom Rating (1-5), Color Label (Green/Yellow/Red), status, and Thai reasons.
    Returns (updated_records, burst_groups_summary).
    """
    if not records:
        return records, []

    # 1. Compute technical flags and composite quality score for every photo
    for rec in records:
        sharp = rec["sharpness"]
        face = rec["face"]
        aes = rec["aesthetic"]

        is_blurry = sharp["sharpness_score"] < config.blur_reject_threshold
        is_soft = (not is_blurry) and (sharp["sharpness_score"] < config.blur_warn_threshold)
        eyes_closed = bool(face["any_eyes_closed"]) and config.reject_closed_eyes
        bad_over = sharp["overexposed_pct"] >= config.overexposure_pct_reject
        bad_under = sharp["underexposed_pct"] >= config.underexposure_pct_reject

        composite = compute_composite_score(
            sharpness_score=sharp["sharpness_score"],
            face_score=face["face_score"],
            aesthetic_score=aes["aesthetic_score"],
            exposure_score=sharp["exposure_score"],
            config=config,
        )

        # Apply strong penalties for hard technical defects so they lose burst comparisons
        ranking_score = composite
        hard_issues: List[str] = []
        if is_blurry:
            ranking_score -= 35.0
            hard_issues.append("เบลอ/โฟกัสหลุด")
        elif is_soft:
            ranking_score -= 10.0

        if eyes_closed:
            ranking_score -= 40.0
            hard_issues.append("หลับตา")

        if bad_over:
            ranking_score -= 20.0
            hard_issues.append("แสงสว่างเกินไป")
        if bad_under:
            ranking_score -= 20.0
            hard_issues.append("ภาพมืดเกินไป")

        rec["composite_score"] = composite
        rec["_ranking_score"] = round(ranking_score, 2)
        rec["_hard_issues"] = hard_issues
        rec["_is_blurry"] = is_blurry
        rec["_is_soft"] = is_soft
        rec["_eyes_closed"] = eyes_closed
        rec["_bad_exposure"] = bad_over or bad_under

    # 2. Group bursts
    timestamps = [r["meta"]["timestamp"] for r in records]
    groups = group_bursts(timestamps, embeddings, config)

    burst_summaries: List[Dict] = []

    for group_idx, member_indices in enumerate(groups):
        group_id = f"B{group_idx + 1:03d}"
        group_size = len(member_indices)

        # Rank members inside the group (highest _ranking_score wins!)
        ranked = sorted(member_indices, key=lambda i: records[i]["_ranking_score"], reverse=True)

        for rank_pos, idx in enumerate(ranked):
            rec = records[idx]
            hard_issues = rec["_hard_issues"]
            comp = rec["composite_score"]
            reasons: List[str] = []

            rec["burst_group_id"] = group_id
            rec["burst_size"] = group_size
            rec["burst_rank"] = rank_pos + 1
            rec["is_burst_best"] = (rank_pos == 0 and group_size > 1)

            if hard_issues:
                # Technical reject -> Red / 1 star
                rec["status"] = "reject"
                rec["rating"] = 1
                rec["label"] = "Red"
                reasons.extend(hard_issues)
                if group_size > 1:
                    reasons.append(f"ช็อตซ้ำ #{rank_pos + 1}/{group_size}")
            elif group_size > 1 and rank_pos > 0:
                # Non-best shot in a burst group
                if rank_pos <= config.keep_burst_runners_up and comp >= config.three_star_cutoff:
                    rec["status"] = "maybe"
                    rec["rating"] = 3
                    rec["label"] = "Yellow"
                    reasons.append(f"ตัวสำรองในชุดซ้ำ (#{rank_pos + 1}/{group_size})")
                    if rec["face"]["best_smile"] >= 0.35:
                        reasons.append("ยิ้มดี เก็บเผื่อเทียบ")
                else:
                    rec["status"] = "reject"
                    rec["rating"] = 2 if comp >= config.three_star_cutoff else 1
                    rec["label"] = "Red"
                    reasons.append(f"รูปซ้ำ (#{rank_pos + 1}/{group_size} มีช็อตที่ดีกว่า)")
            else:
                # Either standalone clean photo OR #1 Best Shot of a burst group
                if comp >= config.five_star_cutoff and not rec["_is_soft"]:
                    rec["status"] = "keep"
                    rec["rating"] = 5
                    rec["label"] = "Green"
                    reasons.append("คัดผ่านดีเยี่ยม")
                elif comp >= config.four_star_cutoff:
                    rec["status"] = "keep"
                    rec["rating"] = 4
                    rec["label"] = "Green"
                    reasons.append("คัดผ่าน")
                elif comp >= config.three_star_cutoff:
                    rec["status"] = "maybe"
                    rec["rating"] = 3
                    rec["label"] = "Yellow"
                    reasons.append("พอใช้/ตรวจดูเพิ่ม")
                else:
                    rec["status"] = "reject"
                    rec["rating"] = 2
                    rec["label"] = "Red"
                    reasons.append("องค์ประกอบหรือแสงยังไม่เด่น")

                if group_size > 1 and rank_pos == 0:
                    reasons.insert(0, f"ดีสุดในชุดซ้ำ {group_size} รูป")
                if rec["_is_soft"]:
                    reasons.append("โฟกัสค่อนข้างนุ่ม")
                if rec["face"]["primary_face_count"] > 0 and rec["face"]["best_smile"] >= 0.35:
                    reasons.append("สีหน้า/รอยยิ้มดี")
                if rec["aesthetic"]["aesthetic_score"] >= 74.0:
                    reasons.append("แสง/องค์ประกอบสวย")

            rec["reasons_th"] = reasons
            rec["reason_text"] = " • ".join(reasons)
            rec["user_override"] = False

            # Clean internal keys
            for k in ("_ranking_score", "_hard_issues", "_is_blurry", "_is_soft", "_eyes_closed", "_bad_exposure"):
                rec.pop(k, None)

        burst_summaries.append(
            {
                "group_id": group_id,
                "size": group_size,
                "best_photo_id": records[ranked[0]]["meta"]["photo_id"],
                "photo_ids": [records[i]["meta"]["photo_id"] for i in member_indices],
            }
        )

    return records, burst_summaries
