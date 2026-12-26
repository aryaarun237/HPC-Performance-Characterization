"""
Common base interface for all HPC framework adapters.
"""

from abc import ABC, abstractmethod


class BaseAdapter(ABC):
    """Base class for workload, benchmark and profiling adapters."""

    def __init__(self, config):
        self.config = config

    @abstractmethod
    def validate(self):
        """Validate configuration and execution prerequisites."""
        pass

    @abstractmethod
    def prepare(self):
        """Prepare the execution environment."""
        pass

    @abstractmethod
    def execute(self):
        """Execute the module."""
        pass

    @abstractmethod
    def collect_results(self):
        """Collect raw execution results."""
        pass

    @abstractmethod
    def parse_results(self, raw_results):
        """Normalize results into the common framework format."""
        pass
