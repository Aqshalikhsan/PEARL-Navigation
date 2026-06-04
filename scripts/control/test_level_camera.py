"""
Level Camera Control — Camera stays horizontal, no tilt during flight.
Camera behaves like a normal flight view, without extreme pitch.
"""

import airsim
import time
import math
from pynput import keyboard

print("=" * 70)
print("LEVEL CAMERA CONTROL")
print("=" * 70)

# Connect
print("\nConnecting...")
client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

# Takeoff
print("Taking off...")
client.takeoffAsync().join()
time.sleep(2)

print("\n" + "=" * 70)
print("CONTROLS:")
print("=" * 70)
print("Movement:")
print("  W: Forward (camera stays level)")
print("  S: Backward")
print("  A: Strafe Left")
print("  D: Strafe Right")
print("  Q: Ascend")
print("  E: Descend")
print("\nRotation:")
print("  Z: Rotate Left")
print("  C: Rotate Right")
print("\nCommands:")
print("  SPACE: Stop")
print("  ESC: Exit")
print("=" * 70)

# Control state
move_forward = False
move_backward = False
move_left = False
move_right = False
move_up = False
move_down = False
rotate_left = False
rotate_right = False
running = True

current_yaw = 0.0   # Track yaw angle in radians
move_speed = 2.0    # m/s
rotate_speed = 30.0 # degrees/sec

def on_press(key):
    global move_forward, move_backward, move_left, move_right
    global move_up, move_down, rotate_left, rotate_right, running

    try:
        if hasattr(key, 'char'):
            if key.char == 'w': move_forward = True
            elif key.char == 's': move_backward = True
            elif key.char == 'a': move_left = True
            elif key.char == 'd': move_right = True
            elif key.char == 'q': move_up = True
            elif key.char == 'e': move_down = True
            elif key.char == 'z': rotate_left = True
            elif key.char == 'c': rotate_right = True
    except AttributeError:
        if key == keyboard.Key.esc:
            print("\nExiting...")
            running = False
        elif key == keyboard.Key.space:
            print("STOP!")
            move_forward = move_backward = move_left = move_right = False
            move_up = move_down = rotate_left = rotate_right = False

def on_release(key):
    global move_forward, move_backward, move_left, move_right
    global move_up, move_down, rotate_left, rotate_right

    try:
        if hasattr(key, 'char'):
            if key.char == 'w': move_forward = False
            elif key.char == 's': move_backward = False
            elif key.char == 'a': move_left = False
            elif key.char == 'd': move_right = False
            elif key.char == 'q': move_up = False
            elif key.char == 'e': move_down = False
            elif key.char == 'z': rotate_left = False
            elif key.char == 'c': rotate_right = False
    except AttributeError:
        pass

# Start keyboard listener
listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

collision_count = 0

def respawn_to_player_start():
    """Respawn back to PlayerStart after a collision."""
    global collision_count, current_yaw
    global move_forward, move_backward, move_left, move_right
    global move_up, move_down, rotate_left, rotate_right

    collision_count += 1

    print(f"\n{'=' * 60}")
    print(f"💥 COLLISION #{collision_count}!")
    print(f"{'=' * 60}")

    # Stop all movement
    move_forward = move_backward = move_left = move_right = False
    move_up = move_down = rotate_left = rotate_right = False

    print("Respawning to PlayerStart...")

    try:
        client.reset()
        time.sleep(1.0)

        client.enableApiControl(True)
        client.armDisarm(True)
        time.sleep(0.5)

        print("Taking off from PlayerStart...")
        client.takeoffAsync(timeout_sec=10).join()
        time.sleep(2.0)

        current_yaw = 0.0

        print("✓ Respawn complete! Ready to fly.")
        print(f"Total collisions: {collision_count}")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"Respawn error: {e}")

print("\n✓ Ready! Camera will stay level (no tilt).")
print("Collision detection: ON — auto respawn to PlayerStart")
print("")

try:
    while running:
        # Check for collision first
        collision_info = client.simGetCollisionInfo()
        if collision_info.has_collided:
            print(f"Object hit: {collision_info.object_name}")
            respawn_to_player_start()
            time.sleep(1)
            continue

        # Calculate velocities in body frame
        vx = 0.0
        vy = 0.0
        vz = 0.0

        if move_forward: vx = move_speed
        elif move_backward: vx = -move_speed

        if move_left: vy = -move_speed
        elif move_right: vy = move_speed

        if move_up: vz = -move_speed * 0.5
        elif move_down: vz = move_speed * 0.5

        # Update yaw
        if rotate_left:
            current_yaw -= math.radians(rotate_speed) * 0.05
        elif rotate_right:
            current_yaw += math.radians(rotate_speed) * 0.05

        # Keep yaw in range [-pi, pi]
        while current_yaw > math.pi: current_yaw -= 2 * math.pi
        while current_yaw < -math.pi: current_yaw += 2 * math.pi

        # Compute yaw rate command
        yaw_rate_cmd = 0
        if rotate_left: yaw_rate_cmd = -math.radians(rotate_speed)
        elif rotate_right: yaw_rate_cmd = math.radians(rotate_speed)

        # Convert body frame velocity to world frame
        world_vx = vx * math.cos(current_yaw) - vy * math.sin(current_yaw)
        world_vy = vx * math.sin(current_yaw) + vy * math.cos(current_yaw)

        # World frame velocity command — keeps camera level naturally
        client.moveByVelocityAsync(
            world_vx,
            world_vy,
            vz,
            duration=0.1,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(False, math.degrees(current_yaw))  # Absolute yaw
        )

        time.sleep(0.05)

except KeyboardInterrupt:
    print("\nInterrupted")

finally:
    print("\n\nLanding...")
    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)
    listener.stop()

    print("\n" + "=" * 60)
    print("SESSION SUMMARY")
    print("=" * 60)
    print(f"Total Collisions: {collision_count}")
    print("=" * 60)
    print("\nDone! 🚁")
