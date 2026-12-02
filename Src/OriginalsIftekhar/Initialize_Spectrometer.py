from pyAndorSDK2 import atmcd, atmcd_errors
import time

# ---------------------------------------------------------
# Initialize Andor SDK / iDus 420 CCD (on Andor SR500i)
# ---------------------------------------------------------

SET_TEMPERATURE = -85          # target CCD temperature, deg C
POLL_INTERVAL_S = 3          # seconds between temperature checks
MAX_WAIT_S = 20 * 60           # give up waiting for stabilization after this long

Codes = atmcd_errors.Error_Codes

sdk = atmcd()

print("Initializing Andor CCD...")
ret = sdk.Initialize("")
print("Initialize:", ret)

if ret != Codes.DRV_SUCCESS:
    raise RuntimeError(f"CCD initialization failed. Error code: {ret}")


# ---------------------------------------------------------
# Get CCD serial number
# ---------------------------------------------------------

ret, serial_number = sdk.GetCameraSerialNumber()

if ret == Codes.DRV_SUCCESS:
    print("CCD serial number:", serial_number)
else:
    print("Could not read CCD serial number. Error code:", ret)


try:
    # -------------------------------------------------------
    # Configure cooler to remain ON / temperature to be
    # maintained even after ShutDown() / process exit.
    # -------------------------------------------------------

    ret = sdk.SetCoolerMode(1)
    print("SetCoolerMode(1) [maintain temperature on ShutDown]:", ret)

    if ret != Codes.DRV_SUCCESS:
        raise RuntimeError(f"Could not set cooler mode. Error code: {ret}")

    # -------------------------------------------------------
    # Turn cooler ON
    # -------------------------------------------------------

    ret = sdk.CoolerON()
    print("CoolerON:", ret)

    if ret != Codes.DRV_SUCCESS:
        raise RuntimeError(f"Could not turn cooler ON. Error code: {ret}")

    # -------------------------------------------------------
    # Set CCD target temperature
    # -------------------------------------------------------

    ret = sdk.SetTemperature(SET_TEMPERATURE)
    print(f"SetTemperature({SET_TEMPERATURE} C):", ret)

    if ret != Codes.DRV_SUCCESS:
        raise RuntimeError(f"Could not set CCD temperature. Error code: {ret}")

    # -------------------------------------------------------
    # Wait until the CCD reaches and stabilizes at the set
    # temperature (or until MAX_WAIT_S elapses).
    # -------------------------------------------------------

    print(f"Waiting for CCD to reach and stabilize at {SET_TEMPERATURE} C "
          f"(checking every {POLL_INTERVAL_S} s, timeout {MAX_WAIT_S} s)...")

    start_time = time.time()
    stabilized = False

    while time.time() - start_time < MAX_WAIT_S:
        ret, current_temp = sdk.GetTemperature()
        elapsed = int(time.time() - start_time)

        status_name = {
            Codes.DRV_TEMP_STABILIZED: "STABILIZED",
            Codes.DRV_TEMP_NOT_REACHED: "NOT REACHED",
            Codes.DRV_TEMP_NOT_STABILIZED: "NOT STABILIZED",
            Codes.DRV_TEMP_DRIFT: "DRIFT",
            Codes.DRV_TEMP_OFF: "OFF",
        }.get(ret, str(ret))

        print(f"  [{elapsed:4d}s] Temperature: {current_temp} C  Status: {status_name}")
        if current_temp < SET_TEMPERATURE:
            break
        if ret == Codes.DRV_TEMP_STABILIZED:
            stabilized = True
            break

        time.sleep(POLL_INTERVAL_S)

    if stabilized:
        print(f"\nCCD reached and stabilized at set temperature ({SET_TEMPERATURE} C).")
    else:
        print(f"\nTimed out after {MAX_WAIT_S} s waiting for stabilization; "
              "continuing anyway. Cooling will continue toward the set point.")

    ret, cooler_status = sdk.IsCoolerOn()
    if ret == Codes.DRV_SUCCESS:
        print("Cooler status:", "ON" if cooler_status else "OFF")

finally:
    # -------------------------------------------------------
    # Cleanly release the SDK/driver handle. Because
    # SetCoolerMode(1) was set above, the cooler and
    # temperature setpoint are maintained by the camera even
    # though ShutDown() is called and the Python process
    # exits -- this is the officially supported way (per the
    # Andor SDK manual) to leave the CCD cooling unattended.
    # -------------------------------------------------------

    ret = sdk.ShutDown()
    print("ShutDown:", ret)
    print("CCD driver handle released. Cooler remains ON and will keep "
          "regulating toward the set temperature after this script exits.")