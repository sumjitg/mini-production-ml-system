"""Mini production ML system for customer-churn prediction.

The package is intentionally import-light: training, batch scoring, the REST
service and the drift monitor all share the schema and configuration defined
here so that column names, category levels and paths never drift apart.
"""

__version__ = "1.0.0"
