"""Forward native GeNN messages to Python logging."""

import logging

from ._genn import IAppender, PlogSeverity


class PythonLogAppender(IAppender):
    """A plog appender which forwards records to a named Python logger."""

    _log_level_map = {
        PlogSeverity.FATAL: logging.CRITICAL,
        PlogSeverity.ERROR: logging.ERROR,
        PlogSeverity.WARNING: logging.WARNING,
        PlogSeverity.INFO: logging.INFO,
        PlogSeverity.DEBUG: logging.DEBUG,
        PlogSeverity.VERBOSE: logging.DEBUG,
    }

    def __init__(self, logger_name):
        IAppender.__init__(self)
        self.logger = logging.getLogger(logger_name)

    def write(self, record):
        try:
            level = self._log_level_map.get(record.severity, logging.INFO)
            if not self.logger.isEnabledFor(level):
                return

            # Copy borrowed native fields into an owned Python LogRecord.
            python_record = self.logger.makeRecord(
                name=self.logger.name, level=level, fn=record.file,
                lno=record.line, msg=record.message, args=(), exc_info=None,
                func=record.func)
            timestamp = record.time
            python_record.relativeCreated += (timestamp - python_record.created) * 1000.0
            python_record.created = timestamp
            python_record.msecs = (timestamp % 1.0) * 1000.0
            python_record.native_thread_id = record.tid
        finally:
            # A conversion or handler exception can retain this frame through
            # its traceback after the native record has been destroyed.
            del record
        self.logger.handle(python_record)


# Native loggers retain raw appender pointers across models. Keep a single
# appender per channel alive at module scope, rather than tying it to a model.
_appenders = {
    channel: PythonLogAppender("pygenn." + channel)
    for channel in ("genn", "code_generator", "transpiler", "runtime", "backend")
}
