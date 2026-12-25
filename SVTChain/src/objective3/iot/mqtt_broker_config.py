"""MQTT configuration plus real and in-process transport adapters."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Event, RLock
import time
from typing import Callable, Protocol

from .schemas import IoTMessage, validate_message, validate_topic

MessageCallback = Callable[[str, bytes, int | None], object]


class TransportUnavailable(RuntimeError):
    """Raised when an optional external transport cannot be used."""


@dataclass(frozen=True, slots=True)
class MqttBrokerConfig:
    host: str = "127.0.0.1"
    port: int = 1883
    keepalive_seconds: int = 30
    qos: int = 1
    connect_timeout_seconds: float = 5.0
    client_id: str = "objective3-gateway"
    username: str | None = None
    password: str | None = None
    tls: bool = False

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("MQTT host cannot be empty")
        if not 1 <= self.port <= 65535:
            raise ValueError("MQTT port must be between 1 and 65535")
        if self.qos not in (0, 1, 2):
            raise ValueError("MQTT QoS must be 0, 1, or 2")
        if self.connect_timeout_seconds <= 0:
            raise ValueError("connect timeout must be positive")


@dataclass(frozen=True, slots=True)
class DeliveryReceipt:
    topic: str
    accepted_subscribers: int
    publish_started_ns: int
    delivery_finished_ns: int
    transport: str
    is_real_mqtt: bool

    @property
    def latency_ms(self) -> float:
        return (self.delivery_finished_ns - self.publish_started_ns) / 1_000_000


class MessageTransport(Protocol):
    transport_name: str
    is_real_mqtt: bool

    def subscribe(self, topic_filter: str, callback: MessageCallback) -> None: ...

    def publish(self, topic: str, message: IoTMessage) -> DeliveryReceipt: ...


def _topic_matches(topic_filter: str, topic: str) -> bool:
    filter_parts = topic_filter.split("/")
    topic_parts = topic.split("/")
    for index, expected in enumerate(filter_parts):
        if expected == "#":
            return index == len(filter_parts) - 1
        if index >= len(topic_parts):
            return False
        if expected != "+" and expected != topic_parts[index]:
            return False
    return len(filter_parts) == len(topic_parts)


class InProcessMessageBus:
    """Synchronous deterministic fallback; this is explicitly **not MQTT**."""

    transport_name = "in_process_test_transport"
    is_real_mqtt = False

    def __init__(self) -> None:
        self._subscriptions: list[tuple[str, MessageCallback]] = []
        self._lock = RLock()

    def subscribe(self, topic_filter: str, callback: MessageCallback) -> None:
        if not topic_filter or not callable(callback):
            raise ValueError("a topic filter and callable callback are required")
        with self._lock:
            self._subscriptions.append((topic_filter, callback))

    def publish(self, topic: str, message: IoTMessage) -> DeliveryReceipt:
        validated = validate_message(message.to_dict())
        validate_topic(topic, validated)
        payload = validated.to_json_bytes()
        started = time.perf_counter_ns()
        accepted = 0
        with self._lock:
            subscriptions = tuple(self._subscriptions)
        for topic_filter, callback in subscriptions:
            if _topic_matches(topic_filter, topic):
                callback(topic, payload, started)
                accepted += 1
        finished = time.perf_counter_ns()
        return DeliveryReceipt(
            topic=topic,
            accepted_subscribers=accepted,
            publish_started_ns=started,
            delivery_finished_ns=finished,
            transport=self.transport_name,
            is_real_mqtt=False,
        )


class PahoMqttTransport:
    """Optional real-MQTT adapter backed by :mod:`paho.mqtt.client`."""

    transport_name = "paho_mqtt"
    is_real_mqtt = True

    def __init__(self, config: MqttBrokerConfig) -> None:
        self.config = config
        self._callbacks: list[tuple[str, MessageCallback]] = []
        self._connected = Event()
        self._connect_error: str | None = None
        self._publish_started: dict[tuple[str, bytes], list[int]] = {}
        self._subscription_events: dict[int, Event] = {}
        self._acknowledged_subscriptions: set[int] = set()
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise TransportUnavailable(
                "paho-mqtt is not installed; real MQTT is unavailable"
            ) from exc
        self._mqtt = mqtt
        try:
            self._client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id=config.client_id,
            )
        except (AttributeError, TypeError):
            self._client = mqtt.Client(client_id=config.client_id)
        if config.username is not None:
            self._client.username_pw_set(config.username, config.password)
        if config.tls:
            self._client.tls_set()
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.on_subscribe = self._on_subscribe

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def _on_connect(self, client: object, userdata: object, flags: object, reason_code: object, properties: object = None) -> None:
        del userdata, flags, properties
        numeric = int(reason_code) if hasattr(reason_code, "__int__") else reason_code
        if numeric == 0:
            self._connected.set()
            for topic_filter, _ in self._callbacks:
                client.subscribe(topic_filter, qos=self.config.qos)
        else:
            self._connect_error = f"broker rejected connection with reason {reason_code}"

    def _on_message(self, client: object, userdata: object, mqtt_message: object) -> None:
        del client, userdata
        received_ns = time.perf_counter_ns()
        payload = bytes(mqtt_message.payload)
        pending = self._publish_started.get((mqtt_message.topic, payload), [])
        published_ns = pending.pop(0) if pending else None
        if not pending:
            self._publish_started.pop((mqtt_message.topic, payload), None)
        for topic_filter, callback in tuple(self._callbacks):
            if _topic_matches(topic_filter, mqtt_message.topic):
                callback(mqtt_message.topic, payload, published_ns)
        self._last_received_ns = received_ns

    def _on_subscribe(
        self,
        client: object,
        userdata: object,
        mid: int,
        reason_codes: object = None,
        properties: object = None,
    ) -> None:
        del client, userdata, reason_codes, properties
        event = self._subscription_events.get(mid)
        if event is not None:
            event.set()
        else:
            self._acknowledged_subscriptions.add(mid)

    def connect(self) -> None:
        try:
            self._client.connect(
                self.config.host,
                self.config.port,
                keepalive=self.config.keepalive_seconds,
            )
            self._client.loop_start()
        except OSError as exc:
            raise TransportUnavailable(f"cannot connect to MQTT broker: {exc}") from exc
        if not self._connected.wait(self.config.connect_timeout_seconds):
            self._client.loop_stop()
            self._client.disconnect()
            reason = self._connect_error or "connection timed out"
            raise TransportUnavailable(f"real MQTT unavailable: {reason}")

    def subscribe(self, topic_filter: str, callback: MessageCallback) -> None:
        self._callbacks.append((topic_filter, callback))
        if self.connected:
            result, message_id = self._client.subscribe(topic_filter, qos=self.config.qos)
            if result != self._mqtt.MQTT_ERR_SUCCESS:
                raise TransportUnavailable(f"MQTT subscribe failed with code {result}")
            event = Event()
            self._subscription_events[message_id] = event
            if message_id in self._acknowledged_subscriptions:
                self._acknowledged_subscriptions.remove(message_id)
                event.set()
            if not event.wait(self.config.connect_timeout_seconds):
                self._subscription_events.pop(message_id, None)
                raise TransportUnavailable("MQTT subscription acknowledgement timed out")
            self._subscription_events.pop(message_id, None)

    def publish(self, topic: str, message: IoTMessage) -> DeliveryReceipt:
        if not self.connected:
            raise TransportUnavailable("real MQTT transport is not connected")
        validate_topic(topic, message)
        started = time.perf_counter_ns()
        payload = message.to_json_bytes()
        self._publish_started.setdefault((topic, payload), []).append(started)
        info = self._client.publish(
            topic, payload=payload, qos=self.config.qos, retain=False
        )
        info.wait_for_publish(timeout=self.config.connect_timeout_seconds)
        if not info.is_published():
            raise TransportUnavailable("MQTT publish acknowledgement timed out")
        finished = time.perf_counter_ns()
        return DeliveryReceipt(
            topic=topic,
            accepted_subscribers=-1,
            publish_started_ns=started,
            delivery_finished_ns=finished,
            transport=self.transport_name,
            is_real_mqtt=True,
        )

    def wait_for_delivery(self, timeout_seconds: float | None = None) -> bool:
        """Wait until this client's subscribed loop has received its publications."""

        deadline = time.monotonic() + (
            timeout_seconds
            if timeout_seconds is not None
            else self.config.connect_timeout_seconds
        )
        while self._publish_started and time.monotonic() < deadline:
            time.sleep(0.005)
        return not self._publish_started

    def close(self) -> None:
        if self.connected:
            self._client.disconnect()
        self._client.loop_stop()
        self._connected.clear()

    def __enter__(self) -> "PahoMqttTransport":
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def probe_mqtt(config: MqttBrokerConfig) -> tuple[bool, str]:
    """Probe a real broker without silently falling back."""

    try:
        transport = PahoMqttTransport(config)
        transport.connect()
    except TransportUnavailable as exc:
        return False, str(exc)
    transport.close()
    return True, "real MQTT broker connection succeeded"
