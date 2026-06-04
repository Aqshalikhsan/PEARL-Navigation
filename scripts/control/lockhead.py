import airsim
import time
from pynput import keyboard

# --- SETTINGS ---
MOVE_SPEED = 3.5    # Slightly reduced to avoid excessive tilt
YAW_RATE = 45       # Smoother rotation
ALTITUDE_LIMIT = -0.6

keys_pressed = {
    'w': False, 's': False, 'a': False, 'd': False,
    'z': False, 'c': False, 'space': False, 'shift': False
}

def on_press(key):
    try: k = key.char
    except AttributeError: k = key.name
    if k in keys_pressed: keys_pressed[k] = True

def on_release(key):
    try: k = key.char
    except AttributeError: k = key.name
    if k in keys_pressed: keys_pressed[k] = False
    if key == keyboard.Key.esc: return False

def setup_drone(client):
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    print("Drone taking off...")
    client.takeoffAsync().join()
    client.simSetCameraPose("0", airsim.Pose(airsim.Vector3r(-2, 0, -1), airsim.to_quaternion(0, 0, 0)))

def main():
    client = airsim.MultirotorClient()
    setup_drone(client)

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    collision_count = 0

    print("CONTROLS ACTIVE: Focus on the Unreal Engine window and use WASD")

    try:
        while listener.running:
            # 1. CHECK FOR COLLISION
            collision_info = client.simGetCollisionInfo()
            state = client.getMultirotorState()
            z_pos = state.kinematics_estimated.position.z_val

            if collision_info.has_collided:
                obj_name = collision_info.object_name.lower()
                # Filter out ground contact during takeoff
                if not (("landscape" in obj_name or "ground" in obj_name) and z_pos > ALTITUDE_LIMIT):
                    collision_count += 1
                    print(f"💥 COLLISION #{collision_count} | Object: {collision_info.object_name}")
                    client.reset()
                    time.sleep(1)
                    setup_drone(client)
                    continue

            # 2. CALCULATE VELOCITY
            vx, vy, vz, yr = 0, 0, 0, 0
            if keys_pressed['w']: vx = MOVE_SPEED
            if keys_pressed['s']: vx = -MOVE_SPEED
            if keys_pressed['a']: vy = -MOVE_SPEED
            if keys_pressed['d']: vy = MOVE_SPEED
            if keys_pressed['space']: vz = -MOVE_SPEED
            if keys_pressed['shift']: vz = MOVE_SPEED
            if keys_pressed['z']: yr = -YAW_RATE
            if keys_pressed['c']: yr = YAW_RATE

            # 3. SEND COMMAND (BODY FRAME)
            # duration=0.1 with sleep=0.05 creates smooth, continuous movement
            client.moveByVelocityBodyFrameAsync(
                vx, vy, vz,
                duration=0.1,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(True, yr)
            )

            time.sleep(0.05)

    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.armDisarm(False)
        client.enableApiControl(False)

if __name__ == "__main__":
    main()
