"""backtester: an event-driven backtesting engine for US equities.

The package is organised by responsibility, mirroring how a real trading
system is split up:

* ``data``       - where prices come from (and the local parquet cache)
* ``engine``     - the event loop and the look-ahead-safe data handler
* ``execution``  - the simulated broker and transaction-cost models
* ``portfolio``  - cash, positions, sizing and risk rules
* ``strategies`` - trading logic that turns market data into signals
* ``analytics``  - performance metrics, benchmark stats, walk-forward
* ``reporting``  - charts and the HTML report
"""

__version__ = "0.1.0"
