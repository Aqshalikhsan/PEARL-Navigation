"""
connect_test.py
Verify AirSim connection before running any control script.
Run this while Unreal Engine 4.27 is in Play mode.
"""

import airsim
import sys


def test_connection():
    print("=" * 50)
    print("AirSim Connection Test")
    print("=" * 50)

    # --- Connection ---
    try:
        client = airsim.MultirotorClient()
        client.confirmConnection()
        print("✓ Connected to AirSim")
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        print("\nMake sure Unreal Engine is in Play mode before running this script.")
        sys.exit(1)

    # --- Vehicle state ---
    try:
        state = client.getMultirotorState()
        pos = state.kinematics_estimated.position
        print(f"✓ Vehicle: Drone_Riset_Aksal")
        print(f"✓ Position: x={pos.x_val:.2f}, y={pos.y_val:.2f}, z={pos.z_val:.2f}")
        print(f"✓ Landed state: {state.landed_state}")
    except Exception as e:
        print(f"✗ Cannot get vehicle state: {e}")
        sys.exit(1)

    # --- Distance sensors ---
    print("\nSensor check:")
    sensors = ["Distance1", "Distance2", "Distance3", "Distance4"]
    all_ok = True
    for s in sensors:
        try:
            data = client.getDistanceSensorData(s, "Drone_Riset_Aksal")
            print(f"  {s}: {data.distance:.2f} m")
        except Exception as e:
            print(f"  {s}: ✗ Error — {e}")
            all_ok = False

    if all_ok:
        print("✓ All sensors active")
    else:
        print("⚠ One or more sensors did not respond — check settings.json")

    print("\n" + "=" * 50)
    print("✓ Connection successful! Ready to run control script.")
    print("  → python scripts/control/lockhead.py")
    print("=" * 50)


if __name__ == "__main__":
    test_connection()
