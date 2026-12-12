from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
)

from korshmer.ui.widgets.material.button import MaterialButton

BEST_TEMPO_TITLE = "Find the Best BPM"
BEST_TEMPO_TEXT = (
    "These tempos come from how slow and how fast the audio clips can "
    "play and still sound natural. Half-time and double-time count as the "
    "same beat."
)
BALANCED_LABEL = "Balanced: {bpm:g} BPM"
BALANCED_TIP = (
    "The middle between the slowest and fastest tempos at which the clips "
    "still sound natural, or, when they share no such tempo, the one that "
    "stretches them least."
)
RANGE_TEXT = "The clips sound natural from {slowest:g} to {fastest:g} BPM."
FASTER_LABEL = "A semitone faster: {bpm:g} BPM"
FASTER_TIP = (
    "The balanced tempo sped up by the step of one semitone, about 6% "
    "faster, for more energy."
)
SLOWER_LABEL = "A semitone slower: {bpm:g} BPM"
SLOWER_TIP = (
    "The balanced tempo slowed down by the step of one semitone, about 6% "
    "slower, for a calmer feel."
)


class BestTempoDialog(QDialog):
    def __init__(self, choices, parent=None):
        super().__init__(parent)
        self.setWindowTitle(BEST_TEMPO_TITLE)
        layout = QVBoxLayout(self)
        text = QLabel(BEST_TEMPO_TEXT)
        text.setWordWrap(True)
        layout.addWidget(text)
        if choices.slowest is not None and choices.fastest is not None:
            span = QLabel(
                RANGE_TEXT.format(
                    slowest=choices.slowest, fastest=choices.fastest
                )
            )
            span.setWordWrap(True)
            layout.addWidget(span)

        self.group = QButtonGroup(self)
        self.options = []
        for label, tip, bpm in (
            (BALANCED_LABEL, BALANCED_TIP, choices.balanced),
            (FASTER_LABEL, FASTER_TIP, choices.faster),
            (SLOWER_LABEL, SLOWER_TIP, choices.slower),
        ):
            button = QRadioButton(label.format(bpm=bpm))
            button.setToolTip(tip)
            button.setAccessibleName(button.text())
            self.group.addButton(button)
            layout.addWidget(button)
            self.options.append((button, bpm))
        self.options[0][0].setChecked(True)

        buttons = QHBoxLayout()
        buttons.addStretch()
        btn_ok = MaterialButton("Use this BPM", role="primary")
        btn_ok.clicked.connect(self.accept)
        btn_cancel = MaterialButton("Cancel", role="tonal")
        btn_cancel.clicked.connect(self.reject)
        buttons.addWidget(btn_cancel)
        buttons.addWidget(btn_ok)
        layout.addLayout(buttons)

    def chosen_bpm(self):
        return next(bpm for button, bpm in self.options if button.isChecked())
