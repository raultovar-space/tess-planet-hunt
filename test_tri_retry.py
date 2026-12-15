"""Offline failures must not use up a survivor's TRICERATOPS retries."""
from vet_all import tri_finished

assert tri_finished({"FPP_mean": 0.01})
assert tri_finished({"skipped": "duplicate"})
assert not tri_finished({"error": "degenerate"})
assert tri_finished({"error": "degenerate", "attempts": 2})
assert not tri_finished({"error": "ConnectionError(... NameResolutionError ...)", "attempts": 2})
print("ok")
