"""Load the frozen, evaluated Stage 1 configuration for later RiskLens modules."""
from experiment import Engine,ROOT,E,read,open_image,load_split,filehash
from inspector import parse_note
from course_support import stable_hash
from PIL import Image
_runtime=None

def inspect(image):
    """Return verdict, defect_type, description, raw response and fallback flag.

    This uses exactly the selected prompt, image transform, example images and
    decoder/parser used by experiment.evaluate. Infrastructure errors propagate;
    malformed model text becomes the explicit manual-review fallback.
    """
    global _runtime
    if _runtime is None:
        split=load_split()
        record=read(E/'selection_v1.json')
        selected=record['payload']
        assert stable_hash(selected)==record['sha256']
        assert selected['plan_sha256']==stable_hash(read(E/'experiment_plan.json'))
        assert selected['split_sha256']==split['sha256']
        for p,h in selected['implementation_sha256'].items():assert filehash(ROOT/p)==h
        engine=Engine()
        assert engine.identity==selected['model']
        pool=split['payload']['splits']['exemplars']
        examples=[(open_image(next(r for r in pool if r['image_id']==ex['image_id']),512),ex['note']) for ex in selected['prompt'].get('examples',[])]
        _runtime=(engine,selected,examples)
    engine,selected,examples=_runtime
    resized=image.convert('RGB').copy()
    resized.thumbnail((selected['longest_edge'],selected['longest_edge']),Image.Resampling.LANCZOS)
    return parse_note(engine.ask(resized,selected['prompt']['text'],examples=examples))
