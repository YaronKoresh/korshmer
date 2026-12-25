import importlib
import sys

from korshmer.utils import system

old_module = importlib.import_module("korshmer.utils.suppress_stderr")


def test_the_old_module_uses_the_shared_silence():
    assert old_module.suppress_stderr is system.suppress_stderr


def test_python_stderr_is_usable_after_silences_end_out_of_order():
    before = sys.stderr
    first = old_module.suppress_stderr()
    second = system.suppress_stderr()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    second.__exit__(None, None, None)
    assert sys.stderr is before
    assert not sys.stderr.closed
