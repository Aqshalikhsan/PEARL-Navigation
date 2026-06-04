import airsim
import time
from pynput import keyboard

# --- SETTINGS ---
MOVE_SPEED = 5      # m/s
YAW_RATE = 60       # degrees/s
ALTITUDE_LIMIT = -0.5

keys_pressed = {
    'w': False, 's': False, 'a': False, 'd': False,
    'z': False, 'c': False, 'space': False, 'shift': False
}

def on_press(key):
    try:
        k = key.char
    except AttributeError:
        k = key.name
    if k in keys_pressed:
        keys_pressed[k] = True

def on_release(key):
    try:
        k = key.char
    except AttributeError:
        k = key.name
    if k in keys_pressed:
        keys_pressed[k] = False
    if key == keyboard.Key.esc:
        return False  # Stop on ESC

def setup_drone(client):
    print("Initializing drone...")
    client.confirmConnection()
    client.enableApiControl(True)
    client.armDisarm(True)
    client.takeoffAsync().join()
    print("✓ Ready! Focus on the Unreal Engine window and move the drone.")

def main():
    client = airsim.MultirotorClient()
    setup_drone(client)

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    collision_count = 0

    try:
        while listener.running:
            # 1. CHECK COLLISION
            collision_info = client.simGetCollisionInfo()
            state = client.getMultirotorState()
            z_pos = state.kinematics_estimated.position.z_val

            if collision_info.has_collided:
                obj_name = collision_info.object_name.lower()
                is_ground = "landscape" in obj_name or "ground" in obj_name

                # Avoid respawn on ground contact during takeoff
                if not (is_ground and z_pos > ALTITUDE_LIMIT):
                    collision_count += 1
                    print(f"💥 COLLISION #{collision_count} with {collision_info.object_name}")

                    # RESET
                    client.reset()
                    time.sleep(1)
                    setup_drone(client)
                    continue

            # 2. PROCESS KEY STATE INTO VELOCITY
            vx = 0
            vy = 0
            vz = 0
            yaw_rate = 0

            if keys_pressed['w']: vx = MOVE_SPEED
            if keys_pressed['s']: vx = -MOVE_SPEED
            if keys_pressed['a']: vy = -MOVE_SPEED
            if keys_pressed['d']: vy = MOVE_SPEED
            if keys_pressed['space']: vz = -MOVE_SPEED
            if keys_pressed['shift']: vz = MOVE_SPEED
            if keys_pressed['z']: yaw_rate = -YAW_RATE
            if keys_pressed['c']: yaw_rate = YAW_RATE

            # 3. SEND COMMAND
            # Body frame so W always moves in the drone's forward direction
            client.moveByVelocityBodyFrameAsync(
                vx, vy, vz,
                duration=0.1,
                drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=airsim.YawMode(True, yaw_rate)
            )

            time.sleep(0.05)

    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.armDisarm(False)
        client.enableApiControl(False)
        print("Done.")

if __name__ == "__main__":
    main()
