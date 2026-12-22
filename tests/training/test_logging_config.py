import logging
import sys

from optastra.training import logging_config
from optastra.training.logging_config import ColorFormatter, MainProcessFilter, setup_logging


def test_setup_logging_writes_file_and_configures_logger_tree(tmp_path):
    logger = setup_logging(tmp_path, filename="optastra.log", color=False)

    child = logging.getLogger("optastra.train")
    child.info("hello world")

    log_path = tmp_path / "optastra.log"
    assert log_path.exists()
    contents = log_path.read_text()
    assert "hello world" in contents

    assert logger.name == "optastra"


def test_color_formatter_wraps_known_levels():
    formatter = ColorFormatter("%(levelname)s:%(message)s")
    record = logging.LogRecord("optastra.train", logging.ERROR, __file__, 1, "boom", (), None)

    formatted = formatter.format(record)
    assert "boom" in formatted
    assert "\033[31m" in formatted
    assert formatted.startswith("\033[31m[")
    assert "| optastra.train ERROR]" in formatted
    assert formatted.endswith("\033[0m: boom")


def _record(level, message="boom %d", args=(1,), exc_info=None):
    return logging.LogRecord("optastra.train", level, __file__, 1, message, args, exc_info)


def test_color_formatter_appends_tracebacks_and_leaves_unknown_levels_uncoloured():
    try:
        raise KeyError("missing")
    except KeyError:
        formatted = ColorFormatter().format(_record(logging.ERROR, exc_info=sys.exc_info()))
    assert ": boom 1\nTraceback" in formatted and "KeyError: 'missing'" in formatted
    assert "\033[" not in ColorFormatter().format(_record(7))


def test_other_ranks_only_emit_tagged_warnings(monkeypatch):
    log_filter = MainProcessFilter()
    assert log_filter.filter(_record(logging.INFO))
    monkeypatch.setattr(logging_config, "is_main_process", lambda: False)
    monkeypatch.setattr(logging_config, "get_rank", lambda: 3)
    assert not log_filter.filter(_record(logging.INFO))
    warning = _record(logging.WARNING)
    assert log_filter.filter(warning) and log_filter.filter(warning)     # seen by two handlers, tagged once
    assert warning.getMessage() == "[rank 3] boom 1"


def test_repeated_setup_does_not_duplicate_handlers(tmp_path):
    name = "optastra_test_setup"
    setup_logging(tmp_path, logger_name=name)
    logger = setup_logging(tmp_path, logger_name=name)
    assert len(logger.handlers) == 2
    assert setup_logging(tmp_path, logger_name=name, console=False, file=False).handlers == []
