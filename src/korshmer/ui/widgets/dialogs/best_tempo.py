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
FASTEST_LABEL = "Fastest: {bpm:g} BPM"
FASTEST_TIP = (
    "The fastest tempo at which the clips still sound natural, or two "
    "semitone steps above the balanced tempo when they share no such range."
)
FASTER_LABEL = "Faster: {bpm:g} BPM"
FASTER_TIP = (
    "Halfway between the balanced and the fastest tempo, or one semitone "
    "step above the balanced tempo when the clips share no natural range."
)
SLOWER_LABEL = "Slower: {bpm:g} BPM"
SLOWER_TIP = (
    "Halfway between the balanced and the slowest tempo, or one semitone "
    "step below the balanced tempo when the clips share no natural range."
)
SLOWEST_LABEL = "Slowest: {bpm:g} BPM"
SLOWEST_TIP = (
    "The slowest tempo at which the clips still sound natural, or two "
    "semitone steps below the balanced tempo when they share no such range."
)


class BestTempoDialog(QDialog):
    def __init__(self, choices, parent=None):
        super().__init__(parent)
        self.setWindowTitle(BEST_TEMPO_TITLE)
        layout = QVBoxLayout(self)
        text = QLabel(BEST_TEMPO_TEXT)
        text.setWordWrap(True)
        layout.addWidget(text)
        if choices.natural:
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
            (FASTEST_LABEL, FASTEST_TIP, choices.fastest),
            (FASTER_LABEL, FASTER_TIP, choices.faster),
            (BALANCED_LABEL, BALANCED_TIP, choices.balanced),
            (SLOWER_LABEL, SLOWER_TIP, choices.slower),
            (SLOWEST_LABEL, SLOWEST_TIP, choices.slowest),
        ):
            if bpm is None:
                continue
            button = QRadioButton(label.format(bpm=bpm))
            button.setToolTip(tip)
            button.setAccessibleName(button.text())
            self.group.addButton(button)
            layout.addWidget(button)
            self.options.append((button, bpm))
            if label == BALANCED_LABEL:
                button.setChecked(True)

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
