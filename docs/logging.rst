.. py:currentmodule:: pygenn

==============
Python logging
==============
PyGeNN forwards native GeNN messages to Python's :mod:`logging` module. You can
capture these messages in notebooks, send them to a file, or handle them with
the same logging configuration as the rest of your application.

The following loggers correspond to the native logging channels:

.. list-table::
    :header-rows: 1

    * - Logger
      - :class:`GeNNModel` argument
    * - ``pygenn.genn``
      - ``genn_log_level``
    * - ``pygenn.code_generator``
      - ``code_gen_log_level``
    * - ``pygenn.transpiler``
      - ``transpiler_log_level``
    * - ``pygenn.runtime``
      - ``runtime_log_level``
    * - ``pygenn.backend``
      - ``backend_log_level``

The constructor arguments retain their :class:`PlogSeverity` values and default
to ``PlogSeverity.WARNING``. A message must pass both its native channel's
severity threshold and Python's logger and handler filters. To see CUDA backend
debug messages, for example:

.. code-block:: python

    import logging
    from pygenn import GeNNModel, PlogSeverity

    # Configure logging in your application, before building the model.
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("pygenn.backend").setLevel(logging.DEBUG)

    model = GeNNModel("float", "example", backend="cuda",
                      backend_log_level=PlogSeverity.DEBUG)

PyGeNN does not install handlers or change the root logger's configuration.
The channel loggers propagate to ``pygenn`` and then to the root logger by
default. Set the level of ``logging.getLogger("pygenn")`` to configure all
channels together, or configure an individual channel as above. An explicit
level on a child logger takes precedence over its parent's level.

Native fatal messages map to Python's ``CRITICAL`` level; both native ``DEBUG``
and ``VERBOSE`` map to ``DEBUG``. Other severity names map directly. Each Python
record preserves the native line, function and timestamp, and the source file
when captured by the native build. Its additional ``native_thread_id`` attribute
contains the originating native thread ID; the usual Python ``thread`` and
``threadName`` fields remain available.

CUDA block-size optimization can emit messages from native worker threads.
PyGeNN releases the GIL while constructing the CUDA backend, and reacquires it
when calling Python model methods or logging handlers. This does not make model
mutation thread-safe: do not modify a model while it is being built.
