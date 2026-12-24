"""Virtual IoT sensing and deterministic replay infrastructure.

The in-process transport exported here is a unit-test/deterministic replay
fallback.  It is deliberately not described as MQTT.  Use
``PahoMqttTransport`` with a reachable broker for real MQTT measurements.
"""

from .event_loop import DatasetPublisher, DeterministicReplay, ReplayReport
from .closed_loop import GatewayStateBoundary, StateBoundaryMetrics
from .gateway import GatewaySnapshot, IoTGateway
from .mqtt_broker_config import (
    InProcessMessageBus,
    MqttBrokerConfig,
    PahoMqttTransport,
)
from .schemas import (
    IoTMessage,
    MeasurementType,
    QualityFlag,
    SchemaValidationError,
)

__all__ = [
    "DatasetPublisher",
    "DeterministicReplay",
    "GatewaySnapshot",
    "GatewayStateBoundary",
    "InProcessMessageBus",
    "IoTGateway",
    "IoTMessage",
    "MeasurementType",
    "MqttBrokerConfig",
    "PahoMqttTransport",
    "QualityFlag",
    "ReplayReport",
    "SchemaValidationError",
    "StateBoundaryMetrics",
]
