def inspect_v0(image):
    """Baseline inspector — weak by design; see the planted bugs above."""
    answer = ask_vlm(image, "Is this defective?", max_new_tokens=30)
    return {"verdict": "DEFECTIVE" if "DEFECT" in answer.upper() else "GOOD",
            "defect_type": None, "description": ""}

# Demonstrate this only on development/reserved images AFTER freezing D1.1.
