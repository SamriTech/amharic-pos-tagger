"""Transparent teaching parameters, not trained WIC estimates or evaluation."""

import numpy as np

from .hmm_model import HMMModel


def make_toy_model() -> HMMModel:
    # N and V occur in published WIC tagset documentation (see README sources).
    # Two tags are used ONLY for the teaching example, not to merge the WIC tagset.
    return HMMModel(
        tags=('N', 'V'),
        vocabulary=('ልጅ', 'ውሻ', 'አየ', 'ሮጠ'),
        pi=np.array([0.8, 0.2]),
        A=np.array([[0.3, 0.7], [0.6, 0.4]]),
        B=np.array([[0.4, 0.35, 0.05, 0.05, 0.15],
                    [0.05, 0.05, 0.4, 0.35, 0.15]]),
        model_kind='toy',
    )


EXAMPLE_SENTENCES = (
    ('ልጅ', 'ውሻ', 'አየ'),
    ('ውሻ', 'ሮጠ'),
    ('አበበ', 'ሮጠ'),  # First token is deliberately outside the toy vocabulary.
)

# Independent, hand-calculated joint maxima for the 3-word example.
# This fixed oracle is deliberately not computed by the decoder.
HAND_RAW_MAXIMA = np.array([[0.32, 0.01], [0.0336, 0.0112], [0.000504, 0.009408]])
HAND_BACKPOINTERS = np.array([[-1, -1], [0, 0], [0, 0]])
HAND_PATH = ('N', 'N', 'V')
