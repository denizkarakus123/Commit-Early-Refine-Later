import json
from types import SimpleNamespace


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def identity(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def model_config(batch_size):
    return SimpleNamespace(task="sudoku", num_puzzle_identifiers=None, batch_size=batch_size,
                           seq_len=None, vocab_size=None, H_cycles=3, L_cycles=6, H_layers=0,
                           L_layers=2, hidden_size=512, expansion=4.0, num_heads=8,
                           pos_encodings="rope", halt_max_steps=16, forward_dtype="float32",
                           mlp_t=False, puzzle_emb_len=16)


def move_carry(carry, device):
    carry.inner_carry.z_L = carry.inner_carry.z_L.to(device)
    carry.inner_carry.z_H = carry.inner_carry.z_H.to(device)
    carry.steps = carry.steps.to(device)
    carry.halted = carry.halted.to(device)
    carry.current_data = {key: value.to(device) for key, value in carry.current_data.items()}
    return carry
