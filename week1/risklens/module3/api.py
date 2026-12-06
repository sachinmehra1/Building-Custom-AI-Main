"""Delivery entry point. Loads selected saved weights; never starts training."""
from runtime import Model,read
from course_support import make_input
_model=None
def analyst_report(defect_note,evidence):
 global _model
 if _model is None:_model=Model(read('stage3_summary.json')['payload']['selected_adapter'])
 return _model.call(make_input(defect_note,evidence))['output']
