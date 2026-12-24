import os
import unittest

from _bootstrap import ROOT  # noqa: F401
from objective3.iot.event_loop import DeterministicReplay
from objective3.iot.gateway import IoTGateway
from objective3.iot.mqtt_broker_config import (
    InProcessMessageBus,
    MqttBrokerConfig,
    PahoMqttTransport,
    TransportUnavailable,
)
from objective3.iot.pv_emulator import PVEmulator


ROWS = [
    {"timestamp": "2020-01-01T00:00:00Z", "power_mw": 1000},
    {"timestamp": "2020-01-01T00:15:00Z", "power_mw": 2000},
    {"timestamp": "2020-01-01T00:30:00Z", "power_mw": 3000},
]


def run_once():
    emulator = PVEmulator("MG1")

    def mapper(row, index):
        del index
        return [(emulator.topic, emulator.observe(row["timestamp"], row["power_mw"]))]

    bus = InProcessMessageBus()
    gateway = IoTGateway()
    seen_history_lengths = []
    gateway.add_listener(lambda message: seen_history_lengths.append(len(gateway.history)))
    report = DeterministicReplay(bus, gateway, mapper).run(ROWS)
    return report, gateway, seen_history_lengths


class MQTTReplayTest(unittest.TestCase):
    def test_in_process_replay_is_deterministic_and_not_called_mqtt(self):
        first, first_gateway, history_lengths = run_once()
        second, second_gateway, _ = run_once()
        self.assertEqual(first.replay_sha256, second.replay_sha256)
        self.assertEqual(first_gateway.snapshot().state_sha256, second_gateway.snapshot().state_sha256)
        self.assertEqual(history_lengths, [1, 2, 3])
        self.assertEqual(first.accepted_messages, 3)
        self.assertFalse(first.is_real_mqtt)
        self.assertEqual(first.transport, "in_process_test_transport")
        self.assertEqual(
            first.latency_metrics["latency_scope"], "in_process_callback_only_not_mqtt"
        )

    def test_gateway_rejects_duplicate_sequence(self):
        emulator = PVEmulator("MG1")
        message = emulator.observe("2020-01-01T00:00:00Z", 1000)
        gateway = IoTGateway()
        self.assertTrue(gateway.ingest(emulator.topic, message).accepted)
        self.assertFalse(gateway.ingest(emulator.topic, message).accepted)
        self.assertEqual(gateway.duplicate_count, 1)

    @unittest.skipUnless(
        os.getenv("OBJECTIVE3_TEST_MQTT") == "1",
        "real MQTT integration disabled; set OBJECTIVE3_TEST_MQTT=1 with Mosquitto running",
    )
    def test_real_mqtt_round_trip(self):
        try:
            transport = PahoMqttTransport(MqttBrokerConfig(client_id="objective3-test"))
            transport.connect()
        except TransportUnavailable as exc:
            self.fail(f"OBJECTIVE3_TEST_MQTT=1 but broker is unavailable: {exc}")
        gateway = IoTGateway()
        transport.subscribe("#", gateway.ingest)
        emulator = PVEmulator("MG1")
        transport.publish(emulator.topic, emulator.observe("2020-01-01T00:00:00Z", 1000))
        self.assertTrue(transport.wait_for_delivery())
        transport.close()
        self.assertEqual(gateway.accepted_count, 1)
        self.assertEqual(len(gateway.receive_latencies_ms), 1)


if __name__ == "__main__":
    unittest.main()
