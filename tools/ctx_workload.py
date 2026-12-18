"""Fixed prompts and greedy step count used by both adapters and timing runs."""

A = ("Once upon a time, a little girl named Lily lived in a house by the river. "
     "Every morning she walked down to the water with her dog and a small paper boat. "
     "The boat had a red sail and a tiny blue flag. One morning the wind blew the boat "
     "under the old wooden bridge. Lily could hear a little voice coming from the other "
     "side of the river. She looked at her dog. The dog looked at the water, then ran "
     "across the bridge. Lily followed him past the tall trees and the garden gate. "
     "There, sitting on a stone beside her boat, was a little green frog. "
     "The frog put on a hat, took a deep breath and said")
B = ("In a quiet village there was a baker who made one hundred loaves of bread every "
     "morning. On Sunday he woke up to find a family of mice in his kitchen.")
EXT = A + ", \"I have lost my way home. Can you help me?\" Lily smiled and answered"
# This second extension exposed a late split-prefill divergence on Stories15M.
EXT_B = B + " The baker opened the door. " + A
STEPS = 64

PROMPTS = {"A": A, "B": B, "X": EXT}
