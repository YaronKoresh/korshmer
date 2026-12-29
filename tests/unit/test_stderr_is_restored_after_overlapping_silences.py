import os
import sys

from korshmer.core import fluidsynth
from korshmer.ui import utils as ui_utils
from korshmer.utils import system


def _same_stderr(before):
    return os.path.samestat(os.fstat(sys.stderr.fileno()), before)


def test_every_module_shares_one_stderr_silence():
    assert fluidsynth.suppress_stderr is system.suppress_stderr
    assert ui_utils.suppress_stderr is system.suppress_stderr


def test_stderr_comes_back_when_silences_end_out_of_order(capfd):
    before = os.fstat(sys.stderr.fileno())
    first = fluidsynth.suppress_stderr()
    second = ui_utils.suppress_stderr()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    second.__exit__(None, None, None)
    assert _same_stderr(before)
