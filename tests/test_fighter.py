import pytest
import game.fighter as mod

CASES = [
    ("fgt_full_state_snapshot", (1,)),
    ("fgt_anim_state_rollback", (1,)),
    ("fgt_audio_event_dedup", (1,)),
    ("fgt_snapshot_deep_copy", (1,)),
    ("fgt_input_frame_bound", (1,)),
    ("fgt_resim_hash", (1,)),
    ("fgt_hitbox_replay", (1,)),
    ("load_fighter", (1,)),
    ("step_fighter", (1,)),
    ("present_fighter", (1,)),
    ("validate_fighter", (1,)),
    ("metrics_fighter", (1,)),
    ("audit_fighter", (1,)),
    ("fallback_fighter", (1,)),
    ("determinism_fighter", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
