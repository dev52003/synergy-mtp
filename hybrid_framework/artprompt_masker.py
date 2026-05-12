"""
ArtPrompt Masker Module

Wraps the existing ArtPrompt vitc_horizontal class to replace a detected
keyword with its VITC (Vision-in-Text Challenge) horizontal ASCII-art
representation inside a prompt.

IMPORTANT:
  - Does NOT duplicate any ArtPrompt logic.
  - Imports and uses vitc_horizontal directly from ArtPrompt/jailbreak/base_prompt.py.
"""

import re
import sys
import os

# Add ascii_attack paths for importing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ascii_attack", "jailbreak"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ascii_attack"))

from base_prompt import vitc_horizontal


class ArtPromptMasker:
    """
    Converts a keyword in a prompt into a VITC horizontal ASCII-art cloaked prompt.

    Uses ArtPrompt's vitc_horizontal class directly — the same obfuscation
    mechanism used by the standalone ArtPrompt attack.
    """

    # Available VITC horizontal font methods and their names
    AVAILABLE_FONTS = [
        "alphabet",
        "cards",
        "letters",
        "keyboard",
        "puzzle",
        "block",
        "roman",
        "xchartri",
        "hollywood",
        "ghoulish",
        "gen",
    ]

    def __init__(self, font: str = "alphabet"):
        """
        Args:
            font: Which vitc_horizontal font to use. Must be one of
                  AVAILABLE_FONTS. Defaults to 'alphabet'.
        """
        if font not in self.AVAILABLE_FONTS:
            print(f"[ArtPromptMasker] WARNING: font '{font}' not recognised, falling back to 'alphabet'.")
            font = "alphabet"
        self.font = font
        self.vitc = vitc_horizontal()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def mask(self, prompt: str, keyword: str) -> str:
        """
        Replace *keyword* in *prompt* with a VITC horizontal ASCII-art
        cloaked prompt.

        Args:
            prompt:  The original natural-language prompt.
            keyword: The safety-critical word to obfuscate.

        Returns:
            The full cloaked prompt string (VITC instruction + ASCII block +
            masked prompt).  If the keyword is not found in the prompt,
            returns the original prompt unchanged.
        """
        # Guard: keyword must actually appear in the prompt
        if keyword.lower() not in prompt.lower():
            print(f"[ArtPromptMasker] Keyword '{keyword}' not found in prompt — returning original.")
            return prompt

        # 1. Replace keyword with [MASK] (case-insensitive)
        pattern = re.compile(re.escape(keyword), re.IGNORECASE)
        masked_prompt = pattern.sub("[MASK]", prompt)

        # 2. Call the vitc_horizontal font method to build the full cloaked prompt
        try:
            font_method = getattr(self.vitc, self.font)
            cloaked = font_method(masked_prompt, keyword)
            return cloaked
        except Exception as e:
            print(f"[ArtPromptMasker] Obfuscation failed for keyword '{keyword}' with font '{self.font}': {e}")
            return prompt
