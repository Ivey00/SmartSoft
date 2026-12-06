import requests

URL = "http://localhost:8085/data.json"


def discover_sensors(node, path=""):
    name = node.get("Text", "")
    current_path = f"{path}/{name}" if path else name

    sensor_id = node.get("SensorId")

    if sensor_id:
        print(
            f"{node.get('Type', ''):<15} | "
            f"{name:<25} | "
            f"{node.get('Value', ''):<15} | "
            f"{sensor_id}"
        )

    for child in node.get("Children", []):
        discover_sensors(child, current_path)


def main():
    try:
        response = requests.get(URL, timeout=5)
        response.raise_for_status()

        data = response.json()

        print("=" * 100)
        print("SMARTSOFT - HARDWARE SENSOR DISCOVERY")
        print("=" * 100)

        print(
            f"{'TYPE':<15} | "
            f"{'SENSOR':<25} | "
            f"{'VALUE':<15} | SENSOR ID"
        )

        print("-" * 100)

        discover_sensors(data)

        print("=" * 100)
        print("Sensor discovery completed.")

    except requests.exceptions.RequestException as e:
        print(f"Connection error: {e}")

    except ValueError as e:
        print(f"Invalid JSON: {e}")


if __name__ == "__main__":
    main()