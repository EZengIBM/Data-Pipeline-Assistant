"""Unit tests for core/visualizer.py components."""

import unittest
import numpy as np
import pandas as pd

from core.visualizer import (
    render_null_distribution_chart,
    render_correlation_heatmap,
    render_distribution_insights,
    render_interactive_chart_builder
)
from core.sample_data import get_domain_demo_data


class TestVisualizer(unittest.TestCase):
    """Test suite for data visualization rendering functions."""

    def setUp(self):
        """Prepare sample datasets."""
        self.df_sample, self.sec_tables = get_domain_demo_data("Finance & Banking", n_rows=100)
        self.df_numeric = pd.DataFrame({
            "A": [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
            "B": [10.0, 20.0, 15.0, 30.0, 25.0, 50.0],
            "Category": ["X", "Y", "X", "Y", "Z", "X"]
        })

    def test_null_distribution_chart(self):
        """Test null distribution chart with missing values and empty data."""
        # Should execute without errors
        render_null_distribution_chart(self.df_numeric)
        render_null_distribution_chart(pd.DataFrame({"Clean": [1, 2, 3]}))
        render_null_distribution_chart(pd.DataFrame())
        render_null_distribution_chart(None)

    def test_correlation_heatmap(self):
        """Test correlation heatmap with numeric and non-numeric columns."""
        render_correlation_heatmap(self.df_numeric)
        render_correlation_heatmap(pd.DataFrame({"A": [1, 2]}))  # Single col edge case
        render_correlation_heatmap(pd.DataFrame())

    def test_distribution_insights(self):
        """Test distribution insights on multi-type dataframe."""
        render_distribution_insights(self.df_sample)
        render_distribution_insights(pd.DataFrame())

    def test_interactive_chart_builder(self):
        """Test interactive chart builder invocation."""
        render_interactive_chart_builder(self.df_sample)
        render_interactive_chart_builder(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
