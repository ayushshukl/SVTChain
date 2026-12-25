import math
import unittest

from _bootstrap import ROOT  # noqa: F401
from objective3.iot.schemas import (
    IoTMessage,
    MeasurementType,
    SchemaValidationError,
    validate_topic,
)


class MQTTMessageSchemaTest(unittest.TestCase):
    def valid(self) -> IoTMessage:
        return IoTMessage.create(
            device_id="MG1-pv-meter",
            timestamp="2020-01-01T05:30:00+05:30",
            sequence=0,
            measurement_type=MeasurementType.PV_POWER,
            values={"power_mw": 1234},
            unit="mW",
        )

    def test_round_trip_is_strict_and_timestamp_is_utc(self):
        message = self.valid()
        self.assertEqual(message.timestamp, "2020-01-01T00:00:00Z")
        self.assertEqual(IoTMessage.from_json(message.to_json_bytes()), message)
        validate_topic("mg/MG1/pv", message)

    def test_unknown_or_missing_fields_are_rejected(self):
        raw = self.valid().to_dict()
        raw["unexpected"] = 1
        with self.assertRaises(SchemaValidationError):
            IoTMessage.from_mapping(raw)
        del raw["unexpected"]
        del raw["unit"]
        with self.assertRaises(SchemaValidationError):
            IoTMessage.from_mapping(raw)

    def test_timezone_naive_and_nonfinite_values_are_rejected(self):
        with self.assertRaises(SchemaValidationError):
            IoTMessage.create(
                device_id="meter",
                timestamp="2020-01-01T00:00:00",
                sequence=0,
                measurement_type=MeasurementType.PV_POWER,
                values={"power_mw": 1},
                unit="mW",
            )
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(SchemaValidationError):
                IoTMessage.create(
                    device_id="meter",
                    timestamp="2020-01-01T00:00:00Z",
                    sequence=0,
                    measurement_type=MeasurementType.PV_POWER,
                    values={"power_mw": value},
                    unit="mW",
                )

    def test_topic_type_mismatch_is_rejected(self):
        with self.assertRaises(SchemaValidationError):
            validate_topic("network/feeder", self.valid())


if __name__ == "__main__":
    unittest.main()
