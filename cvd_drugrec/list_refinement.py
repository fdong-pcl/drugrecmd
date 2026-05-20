from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ActionType = Literal["add_compound", "add_drug", "remove_drug", "replace_drug", "adjust_dose"]


@dataclass
class RefinementAction:
    action_type: ActionType
    compound: str | None = None
    drug: str | None = None
    replacement_drug: str | None = None
    dose: str | None = None
    reason: str | None = None


def apply_action(state: dict, action: RefinementAction) -> dict:
    """Apply one FLAME-style refinement action to a recommendation state."""
    state = {
        "compounds": list(state.get("compounds", [])),
        "drugs": list(state.get("drugs", [])),
        "doses": dict(state.get("doses", {})),
    }
    if action.action_type == "add_compound" and action.compound and action.compound not in state["compounds"]:
        state["compounds"].append(action.compound)
    elif action.action_type == "add_drug" and action.drug and action.drug not in state["drugs"]:
        state["drugs"].append(action.drug)
        if action.dose:
            state["doses"][action.drug] = action.dose
    elif action.action_type == "remove_drug" and action.drug in state["drugs"]:
        state["drugs"].remove(action.drug)
        state["doses"].pop(action.drug, None)
    elif action.action_type == "replace_drug" and action.drug in state["drugs"] and action.replacement_drug:
        idx = state["drugs"].index(action.drug)
        state["drugs"][idx] = action.replacement_drug
        old_dose = state["doses"].pop(action.drug, None)
        state["doses"][action.replacement_drug] = action.dose or old_dose
    elif action.action_type == "adjust_dose" and action.drug and action.dose:
        state["doses"][action.drug] = action.dose
    return state
