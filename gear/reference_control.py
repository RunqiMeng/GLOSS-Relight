"""Reference-only lighting control for an aligned first-frame Source/Reference pair.

The original A4 renderer, observed RGB gain and fitted coefficient solver are
reused. Candidate positions are only proxy lighting hypotheses, not calibrated
or recovered physical light locations.
"""
import numpy as np
from gear.lighting import LIMIT, BASE, EPS, bases, fit_paired, observed_gain, anchor_from_observation

CANDIDATES = (
    ("ambient", None),
    ("left", [-1.1, 0., .1]),
    ("upper_left", [-.78, -.78, .1]),
    ("top", [0., -1.1, .1]),
    ("upper_right", [.78, -.78, .1]),
    ("right", [1.1, 0., .1]),
)
DIRECTION_PENALTY = .02  # In log-gain units; prefer ambient for near-ties.
DIRECTION_PHRASE = {"left":"the left","upper_left":"the upper left","top":"above",
                    "upper_right":"the upper right","right":"the right"}
LUMA = np.array([.2126,.7152,.0722])


def describe_reference(geom, recipe, candidate, gain, confidence):
    """Produce a compact deterministic lighting caption, not a VLM prediction."""
    valid=geom[3][0].numpy()
    w=np.maximum(confidence[0].numpy(),0)*valid
    if w.sum() < 1e-6:
        return ("Relight the scene according to the reference lighting. Preserve the original scene and motion.",
                dict(description_status="insufficient_support"))
    # Confidence-weighted relative color, before clipping to display RGB.
    avg=(gain.numpy()*LIMIT*w[None]).sum((1,2))/w.sum()
    chroma=float(avg[2]-avg[0])
    brightness=float(LUMA @ avg)
    if chroma>.20: color="cool blue"
    elif chroma<-.20: color="warm"
    else: color="neutral"
    exposure=("reduced overall brightness" if brightness<-.25 else
              "increased overall brightness" if brightness>.25 else "approximately unchanged exposure")
    near,point,_,sky,_=(v.numpy() for v in bases(geom,recipe))
    ambient=np.maximum((BASE+EPS)*np.exp(np.asarray(recipe.get("global_log",[0,0,0]))[:,None,None]+
                         np.asarray(recipe.get("near_log",[0,0,0]))[:,None,None]*near[None]),EPS)*(.5+sky[None])
    point_rgb=np.asarray(recipe.get("target_point_rgb",[0,0,0]))[:,None,None]*point[None]
    wa=float((ambient.mean(0)*w).sum())
    wp=float((point_rgb.mean(0)*w).sum())
    point_fraction=wp/max(wa+wp,1e-8)
    if candidate in DIRECTION_PHRASE and point_fraction>=.15:
        light=f"{color} directional lighting from {DIRECTION_PHRASE[candidate]}"
    elif color=="cool blue" and brightness<-.25:
        light="cool diffuse blue-hour lighting"
    else:
        light=f"soft {color} ambient lighting"
    prompt=f"Relight the scene with {light}, with {exposure}. Preserve the original scene and motion."
    return prompt, dict(description_status="heuristic", mean_log_rgb_gain=avg.tolist(),
                       mean_log_luma_proxy=brightness, target_point_fraction=point_fraction,
                       auto_color=color, auto_exposure=exposure, direction_in_prompt=bool(candidate in DIRECTION_PHRASE and point_fraction>=.15))


def infer_reference(geom, source, reference):
    """No external text, target-video frames after the anchor, or target geometry."""
    gain,confidence=observed_gain(source,reference,*geom[1].shape[-2:])
    candidates=[]
    best=None
    valid_conf=float((confidence*geom[3]).mean())
    # The same solver, bounds, confidence and renderer are used for every proxy.
    # In underexposed or poorly aligned cases retain the observed RGB anchor.
    for name,pos in CANDIDATES:
        initial={} if pos is None else {"position":pos}
        if valid_conf<.08:
            candidates.append(dict(name=name,status="insufficient_reliable_support"))
            continue
        try:
            recipe,audit=fit_paired(geom,source,reference,initial)
            score=float(audit["weighted_mae"])+(0. if pos is None else DIRECTION_PENALTY)
            candidates.append(dict(name=name,status=audit["status"],weighted_mae=float(audit["weighted_mae"]),score=score))
            if best is None or score<best[0]:
                best=(score,name,recipe,audit)
        except ValueError as exc:
            candidates.append(dict(name=name,status="rejected",reason=str(exc)))
    if best is None:
        name,recipe,audit="ambient",{},dict(status="automatic_ambient_diffuse_fallback",
                                            reason="No reliable candidate passed the existing fitting checks.")
    else:
        _,name,recipe,audit=best
    anchor,recipe,audit=anchor_from_observation(geom,source,reference,recipe,audit,observation=(gain,confidence))
    prompt,description=describe_reference(geom,recipe,name,gain,confidence)
    audit.update(reference_mode="reference_only",selected_candidate=name,candidates=candidates,
                 directional_penalty=DIRECTION_PENALTY,generated_prompt=prompt, user_prompt=False,
                 reliable_geometry_confidence=valid_conf,**description)
    return anchor,recipe,prompt,audit
