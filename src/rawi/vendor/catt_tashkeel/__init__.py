# Vendored from catt-tashkeel 1.0.2 (https://github.com/abjadai/catt), Apache License 2.0.
# Copyright Faris Alasmary / Abjad AI. models.py as modified in the tiny-voca-arabic Space.
# Modified for Rawi: see src/rawi/vendor/README.md. License: ./LICENSE

"""
CATT: Character-based Arabic Tashkeel Transformer package.
"""

from .models import CATTEncoderDecoder, CATTEncoderOnly
from .utils import remove_non_arabic

__version__ = "1.0.2"
__author__ = "Faris Alasmary"
__email__ = "farisalasmary@gmail.com"
