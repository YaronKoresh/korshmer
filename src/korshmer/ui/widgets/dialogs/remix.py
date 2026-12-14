from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
)

from korshmer.audio_processing.remix_structure import RemixChoice
from korshmer.ui.widgets.material.button import MaterialButton

REMIX_DIALOG_TITLE = "Make a Remix"
NEW_TUNE_LABEL = "New chords around the vocal"
NEW_TUNE_TIP = (
    "Moves the sung notes to a new melody in the same key, "
    "so the vocal sings a different tune with the same words and timing."
)
LEAD_LABEL = "Add a lead melody"
LEAD_TIP = "Adds an instrument melody that answers the vocal."
STRUCTURE_LABEL = "Remix the structure"
STRUCTURE_TIP = (
    "Adds an intro before the vocal, a break before its last part "
    "and an outro after it."
)


class RemixDialog(QDialog):
    def __init__(self, styles, parent=None):
        super().__init__(parent)
        self.setWindowTitle(REMIX_DIALOG_TITLE)
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Style of the new backing:"))
        self.combo_style = QComboBox()
        self.combo_style.addItems(list(styles))
        self.combo_style.setAccessibleName("Remix style")
        layout.addWidget(self.combo_style)

        self.check_tune = self._option(layout, NEW_TUNE_LABEL, NEW_TUNE_TIP)
        self.check_lead = self._option(layout, LEAD_LABEL, LEAD_TIP)
        self.check_structure = self._option(
            layout, STRUCTURE_LABEL, STRUCTURE_TIP
        )

        buttons = QHBoxLayout()
        buttons.addStretch()
        btn_ok = MaterialButton("Remix", role="primary")
        btn_ok.clicked.connect(self.accept)
        btn_cancel = MaterialButton("Cancel", role="tonal")
        btn_cancel.clicked.connect(self.reject)
        buttons.addWidget(btn_cancel)
        buttons.addWidget(btn_ok)
        layout.addLayout(buttons)

    @staticmethod
    def _option(layout, label, tip):
        box = QCheckBox(label)
        box.setToolTip(tip)
        box.setAccessibleName(label)
        layout.addWidget(box)
        return box

    def choice(self):
        return RemixChoice(
            style=self.combo_style.currentText(),
            new_tune=self.check_tune.isChecked(),
            lead=self.check_lead.isChecked(),
            structure=self.check_structure.isChecked(),
        )
