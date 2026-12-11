"""Python logging semantics and the CUDA optimiser's threaded logging path."""

import ctypes
import faulthandler
import gc
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from pygenn import GeNNModel, PlogSeverity, create_neuron_model
from pygenn._logging import PythonLogAppender
from pygenn.genn_model import backend_modules


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def adapter():
    appender = PythonLogAppender("pygenn.test_logging")
    logger = appender.logger
    old_state = (logger.level, logger.disabled, logger.propagate,
                 logger.handlers[:], logger.filters[:],
                 logging.root.manager.disable)
    handler = _CaptureHandler()
    logger.setLevel(logging.DEBUG)
    logger.disabled = False
    logger.propagate = False
    logger.handlers = [handler]
    logger.filters = []
    logging.disable(logging.NOTSET)
    try:
        yield appender, handler
    finally:
        (level, logger.disabled, logger.propagate, logger.handlers,
         logger.filters, disabled_level) = old_state
        logger.setLevel(level)
        logging.disable(disabled_level)
        handler.close()


def _record(severity=PlogSeverity.INFO):
    # A native record is only borrowed during write; the handler must receive
    # an independent Python LogRecord containing its source information.
    return SimpleNamespace(severity=severity, message="native message: 50%",
                           file="native_source.cc", line=123,
                           func="native_function", time=1700000000.125,
                           tid=345)


@pytest.mark.parametrize("severity, expected", [
    (PlogSeverity.FATAL, logging.CRITICAL),
    (PlogSeverity.ERROR, logging.ERROR),
    (PlogSeverity.WARNING, logging.WARNING),
    (PlogSeverity.INFO, logging.INFO),
    (PlogSeverity.DEBUG, logging.DEBUG),
    (PlogSeverity.VERBOSE, logging.DEBUG),
])
def test_native_log_levels_and_source(adapter, severity, expected):
    appender, handler = adapter
    native = _record(severity)
    appender.write(native)
    native.message = "the borrowed record has gone away"

    assert len(handler.records) == 1
    record = handler.records[0]
    assert record.name == "pygenn.test_logging"
    assert record.levelno == expected
    assert record.getMessage() == "native message: 50%"
    assert record.pathname == "native_source.cc"
    assert record.lineno == 123
    assert record.funcName == "native_function"
    assert record.created == pytest.approx(1700000000.125)
    assert record.msecs == pytest.approx(125.0)
    assert record.native_thread_id == 345
    assert record.thread == threading.get_ident()


def test_python_logging_controls_native_records(adapter):
    appender, handler = adapter
    logger = appender.logger

    logger.setLevel(logging.WARNING)
    appender.write(_record(PlogSeverity.INFO))
    appender.write(_record(PlogSeverity.WARNING))
    assert [r.levelno for r in handler.records] == [logging.WARNING]

    handler.records.clear()
    logger.disabled = True
    appender.write(_record(PlogSeverity.ERROR))
    logger.disabled = False
    logging.disable(logging.CRITICAL)
    appender.write(_record(PlogSeverity.ERROR))
    logging.disable(logging.NOTSET)
    logger.addFilter(lambda record: False)
    appender.write(_record(PlogSeverity.ERROR))
    logger.filters.clear()
    handler.setLevel(logging.CRITICAL)
    appender.write(_record(PlogSeverity.ERROR))
    assert handler.records == []


def test_python_log_level_is_inherited(adapter):
    appender, handler = adapter
    parent = logging.getLogger("pygenn")
    old_level = parent.level
    try:
        parent.setLevel(logging.ERROR)
        appender.logger.setLevel(logging.NOTSET)
        appender.write(_record(PlogSeverity.WARNING))
        appender.write(_record(PlogSeverity.ERROR))
        assert [r.levelno for r in handler.records] == [logging.ERROR]
    finally:
        parent.setLevel(old_level)


def _counter_model(name, backend_name, **preferences):
    model = GeNNModel("float", name, backend=backend_name,
                      genn_log_level=PlogSeverity.DEBUG,
                      code_gen_log_level=PlogSeverity.DEBUG,
                      # Deliberately differ from runtime: an argument-order
                      # mistake must not silently disable runtime records.
                      transpiler_log_level=PlogSeverity.NONE,
                      runtime_log_level=PlogSeverity.DEBUG,
                      backend_log_level=PlogSeverity.DEBUG, **preferences)
    model.dt = 1.0
    counter = create_neuron_model("LoggingCounter", vars=[("v", "scalar")],
                                  sim_code="v += 1.0;")
    population = model.add_neuron_population("neurons", 32, counter, {},
                                            {"v": 0.0})
    return model, population


def _run_counter(model, population, output):
    model.build(path_to_model=str(output))
    model.load()
    try:
        model.step_time()
        population.vars["v"].pull_from_device()
        np.testing.assert_array_equal(
            np.asarray(population.vars["v"].values).reshape(-1),
            np.ones(32))
    finally:
        model.unload()


def test_cpu_logging_survives_model_collection(tmp_path, caplog):
    if "single_threaded_cpu" not in backend_modules:
        pytest.skip("GeNN's single-threaded CPU backend is unavailable")

    with caplog.at_level(logging.DEBUG, logger="pygenn"):
        for index in range(2):
            caplog.clear()
            output = tmp_path / str(index)
            output.mkdir()
            model, population = _counter_model(
                "logging_cpu", "single_threaded_cpu")
            _run_counter(model, population, output)

            code_records = [r for r in caplog.records
                            if r.name == "pygenn.code_generator"]
            runtime_records = [r for r in caplog.records
                               if r.name == "pygenn.runtime"]
            assert code_records
            assert runtime_records
            # plog only supplies a filename with PLOG_CAPTURE_FILE enabled.
            assert all(r.lineno > 0 and r.funcName
                       for r in code_records + runtime_records)
            # Exactly one allocation record also catches duplicate appenders
            # accumulating between model initialisations.
            assert sum("Allocating memory for neuron group 'neurons'"
                       in r.getMessage() for r in runtime_records) == 1
            del population, model
            gc.collect()


def test_cpu_transpiler_error_reaches_python_logging(tmp_path, caplog):
    if "single_threaded_cpu" not in backend_modules:
        pytest.skip("GeNN's single-threaded CPU backend is unavailable")

    model = GeNNModel("float", "logging_invalid_code",
                      backend="single_threaded_cpu",
                      transpiler_log_level=PlogSeverity.ERROR,
                      runtime_log_level=PlogSeverity.NONE)
    invalid = create_neuron_model("LoggingInvalidCode",
                                  vars=[("v", "scalar")], sim_code="v += ;")
    model.add_neuron_population("neurons", 1, invalid, {}, {"v": 0.0})
    with caplog.at_level(logging.ERROR, logger="pygenn.transpiler"):
        with pytest.raises(RuntimeError, match="Parse error"):
            model.build(path_to_model=str(tmp_path))

    records = [record for record in caplog.records
               if record.name == "pygenn.transpiler"]
    assert records
    assert all(record.levelno == logging.ERROR for record in records)
    assert any("Error" in record.getMessage() for record in records)


def _cuda_unavailable_reason():
    if "cuda" not in backend_modules:
        return "GeNN's CUDA backend is unavailable"
    cuda_path = os.environ.get("CUDA_PATH")
    nvcc = "nvcc.exe" if os.name == "nt" else "nvcc"
    if not cuda_path or not (Path(cuda_path) / "bin" / nvcc).is_file():
        return "CUDA_PATH must point to a toolkit containing nvcc"
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        status = driver.cuInit(0)
        if status:
            return f"CUDA driver initialization failed (status {status})"
        count = ctypes.c_int()
        status = driver.cuDeviceGetCount(ctypes.byref(count))
        if status or count.value == 0:
            return f"No usable CUDA device (status {status})"
    except OSError as error:
        return f"CUDA driver library is unavailable: {error}"
    return None


def _cuda_child(output, raise_from_handler):
    reason = _cuda_unavailable_reason()
    if reason is not None:
        print("CUDA_UNAVAILABLE: " + reason, flush=True)
        return 77

    faulthandler.enable()
    faulthandler.dump_traceback_later(60, repeat=True)
    main_thread = threading.get_ident()
    sentinel = "logging handler failed on an optimiser worker"

    class Handler(_CaptureHandler):
        def emit(self, record):
            super().emit(record)
            if raise_from_handler and record.thread != main_thread:
                raise RuntimeError(sentinel)

    handler = Handler()
    logger = logging.getLogger("pygenn.backend")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    cuda = backend_modules["cuda"]
    preferences = dict(manual_device_id=0,
                       device_select_method=cuda.DeviceSelect.MANUAL,
                       block_size_select_method=cuda.BlockSizeSelect.OCCUPANCY)
    model, population = _counter_model("logging_cuda", "cuda", **preferences)
    try:
        if raise_from_handler:
            try:
                model.build(path_to_model=str(output))
            except RuntimeError as error:
                assert sentinel in str(error), str(error)
            else:
                raise AssertionError("Worker logging exception was not propagated")

            assert any(r.thread != main_thread for r in handler.records)
            # The failed optimiser must leave logging and CUDA usable in this
            # interpreter; a new process would hide a corrupted context.
            raise_from_handler = False
            handler.records.clear()
            del population, model
            gc.collect()
            recovery_output = output / "after_error"
            recovery_output.mkdir()
            model, population = _counter_model(
                "logging_cuda_recovery", "cuda", **preferences)
            _run_counter(model, population, recovery_output)
        else:
            _run_counter(model, population, output)

        worker_records = [r for r in handler.records if r.thread != main_thread]
        assert worker_records, "No optimiser worker reached Python logging"
        assert all(r.name == "pygenn.backend" for r in worker_records)
        print("CUDA_LOGGING_OK", flush=True)
        return 0
    finally:
        logger.removeHandler(handler)
        handler.close()
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("raise_from_handler", [False, True],
                         ids=["build-and-run", "worker-exception"])
def test_cuda_worker_logging_subprocess(tmp_path, raise_from_handler):
    """A blocked native join must fail the test, not hang the pytest process."""
    if "cuda" not in backend_modules:
        pytest.skip("GeNN's CUDA backend is unavailable")
    command = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--cuda-child", str(tmp_path),
               "raise" if raise_from_handler else "capture"]
    log_path = tmp_path / "cuda_logging.log"
    timed_out = False
    # A file also avoids waiting indefinitely for a compiler subprocess that
    # inherited a pipe after the Python process has been killed.
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=(os.name != "nt"))
        try:
            process.wait(timeout=240)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    output = log_path.read_text(errors="replace")
    assert not timed_out, ("CUDA logging subprocess timed out; possible GIL "
                           "deadlock.\n" + output)
    if process.returncode == 77 and "CUDA_UNAVAILABLE:" in output:
        pytest.skip(output.strip())
    assert process.returncode == 0, output
    assert "CUDA_LOGGING_OK" in output, output


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--cuda-child":
        raise SystemExit("This module is run by pytest or its CUDA subprocess test")
    raise SystemExit(_cuda_child(Path(sys.argv[2]), sys.argv[3] == "raise"))
