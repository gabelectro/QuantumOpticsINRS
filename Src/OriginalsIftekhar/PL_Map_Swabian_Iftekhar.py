import numpy as np
import time
import os
import socket
import subprocess
import sys
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('QtAgg')
from datetime import datetime
from AMC import Device            # or: from attocube.amc import AMCDevice
from Swabian import TimeTagger                 # pip-installable: python-timetagger
import pyvisa

# ---- Device availability / lock release ----
# Names of programs that are known to grab the Time Tagger (USB) or the AMC100
# (TCP/9090 + web UI) and therefore block this script.
TT_PROCESS_NAMES = [
    "TimeTagger", "TimeTaggerWebApp", "TimeTaggerLab", "Swabian",
    "Pulse Streamer", "ttwebapp",
]
AMC_PROCESS_NAMES = [
    "Daisy", "AMC", "attocube", "AMC-Control",
]
AMC_IP = "192.168.1.1"
AMC_PORT = 9090


def _iter_processes():
    """Yield (pid, name, cmdline) for all running processes. psutil if available,
    otherwise fall back to the platform's own process listing."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                yield p.info["pid"], (p.info["name"] or ""), " ".join(p.info["cmdline"] or [])
            except Exception:
                continue
        return
    # --- fallback: no psutil installed ---
    if sys.platform.startswith("win"):
        cmd = ["wmic", "process", "get", "ProcessId,Name,CommandLine", "/format:csv"]
    else:
        cmd = ["ps", "-eo", "pid=,comm=,args="]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception as e:
        print(f"  [warn] cannot list processes ({e}); skipping lock check.")
        return
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        if sys.platform.startswith("win"):
            parts = line.split(",")
            if len(parts) < 4 or not parts[-1].strip().isdigit():
                continue
            yield int(parts[-1].strip()), parts[-2].strip(), ",".join(parts[1:-2])
        else:
            parts = line.split(None, 2)
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            yield int(parts[0]), parts[1], (parts[2] if len(parts) > 2 else "")


def _kill(pid, label):
    """Ask a process to quit, then force it if it refuses."""
    me = os.getpid()
    if pid == me:
        return False
    try:
        import psutil
        p = psutil.Process(pid)
        print(f"  closing '{label}' (pid {pid}) ...")
        p.terminate()
        try:
            p.wait(timeout=5)
        except psutil.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
        return True
    except ImportError:
        print(f"  closing '{label}' (pid {pid}) ...")
        try:
            if sys.platform.startswith("win"):
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                               capture_output=True, timeout=20)
            else:
                import signal
                os.kill(pid, signal.SIGTERM)
                time.sleep(2)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            return True
        except Exception as e:
            print(f"  [warn] could not close pid {pid}: {e}")
            return False
    except Exception as e:
        print(f"  [warn] could not close pid {pid}: {e}")
        return False


def close_blocking_processes(names, extra_keywords=()):
    """Close every running process whose name/cmdline matches one of `names`.
    Returns the number of processes that were closed."""
    needles = [n.lower() for n in list(names) + list(extra_keywords)]
    closed = 0
    for pid, name, cmdline in list(_iter_processes()):
        hay = f"{name} {cmdline}".lower()
        # never kill this script itself or its interpreter
        if pid == os.getpid():
            continue
        if any(n in hay for n in needles):
            # skip our own python process running this file
            if os.path.basename(__file__).lower() in hay:
                continue
            if _kill(pid, name or str(pid)):
                closed += 1
    if closed:
        time.sleep(3.0)   # give the OS time to release the USB / socket handle
    return closed


def ensure_timetagger_available(retries=2):
    """Make sure no other software holds the Time Tagger, then return an open
    TimeTagger handle."""
    print("Checking Time Tagger availability...")
    for attempt in range(retries + 1):
        try:
            serials = TimeTagger.scanTimeTagger()
        except Exception:
            serials = None
        if serials is not None and len(serials) == 0 and attempt == 0:
            print("  no free Time Tagger reported - looking for software holding it.")
            close_blocking_processes(TT_PROCESS_NAMES)
            continue
        try:
            tagger = TimeTagger.createTimeTagger()
            print(f"  Time Tagger available (serial {tagger.getSerial()}).")
            return tagger
        except Exception as e:
            print(f"  Time Tagger busy/unavailable: {e}")
            if attempt == retries:
                raise RuntimeError(
                    "Time Tagger is still in use by another process. Close the "
                    "Time Tagger / Swabian software (or the other Python session) "
                    "and run again."
                ) from e
            n = close_blocking_processes(TT_PROCESS_NAMES)
            print(f"  closed {n} blocking process(es); retrying...")
            try:
                TimeTagger.freeTimeTagger
            except AttributeError:
                pass
    raise RuntimeError("Time Tagger could not be opened.")


def ensure_amc_available(ip=AMC_IP, port=AMC_PORT, retries=2):
    """Make sure the AMC100 control port is reachable and not held by another
    client (Daisy / a previous Python session), then return a connected Device."""
    print(f"Checking AMC100 availability at {ip}:{port} ...")
    for attempt in range(retries + 1):
        reachable = False
        try:
            with socket.create_connection((ip, port), timeout=3):
                reachable = True
        except OSError as e:
            print(f"  cannot reach AMC control port: {e}")
        if reachable:
            try:
                amc = Device(ip)
                amc.connect()
                print("  AMC100 available.")
                return amc
            except Exception as e:
                print(f"  AMC100 refused the connection (likely in use): {e}")
        if attempt == retries:
            raise RuntimeError(
                f"AMC100 at {ip} is unreachable or still in use. Close Daisy / the "
                "AMC web interface or any other Python session and run again."
            )
        n = close_blocking_processes(AMC_PROCESS_NAMES)
        print(f"  closed {n} blocking process(es); retrying...")
        time.sleep(2.0)
    raise RuntimeError("AMC100 could not be opened.")


# ---- Stage abstraction ----
class AMC_Axis:
    def __init__(self, dev, axis_id):
        self.dev = dev
        self.axis_id = axis_id
        self.ref_pos = self.dev.control.getReferencePosition(self.axis_id)
        self.amplitude = self.dev.control.getControlAmplitude(self.axis_id)  # Get the amplitude of the axis
        self.range = self.dev.control.getControlTargetRange(self.axis_id)  # Get the range of the axis
        self.freq = self.dev.control.getControlFrequency(self.axis_id)  # Get the frequency of the axis
        self.steptime = 1.0 / self.freq  # Calculate the step time based on frequency
    def enable(self):
        self.dev.control.setControlOutput(self.axis_id, True)

    def disable(self):
        self.dev.control.setControlOutput(self.axis_id, False)

    def closedloop(self,enable=True):
        self.dev.control.setControlMove(self.axis_id, enable)

    def move_abs(self, target_um,fastscan = True,maxerr_um = 0.1,stbcheck = False):
        initime = time.time()
        pos_nm = int(target_um * 1e3)
        perror = 0
        basetimeout = 3.0  # seconds
        moving = False
        self.dev.move.setControlTargetPosition(self.axis_id, pos_nm)
        pos_um = self.dev.move.getPosition(self.axis_id) / 1e3
        perror = pos_um - target_um
        estdur = perror * self.steptime #1 step = 1 um
        timeout = estdur + basetimeout  # seconds
        #while not self.dev.status.getStatusTargetRange(self.axis_id):
        while self.dev.status.getStatusMoving(self.axis_id):
            moving = True
            if abs(perror) < maxerr_um:
                if fastscan:
                    break
                pos_um = self.dev.move.getPosition(self.axis_id) / 1e3
                perror = pos_um - target_um 
            if time.time() - initime > timeout: 
                print(f"Timeout: Axis {self.axis_id} did not reach target position within {timeout} seconds.")
                break
        if not fastscan:
            while abs(perror) < maxerr_um:
                pos_um = self.dev.move.getPosition(self.axis_id) / 1e3
                perror = pos_um - target_um 
                if time.time() - initime > timeout: 
                    print(f"Timeout: Axis {self.axis_id} did not reach target position within {timeout} seconds.")
                    break
        return perror,moving

    def get_pos(self):
        return self.dev.move.getPosition(self.axis_id) / 1e3

#///// realtime

def sweep_multi(devices, starts, stops, npts, measure_func, count_func, filename,
                reset=True, wait_time=0.05,
                serpentine=False, verbose=False,
                live_plot=False):
    """
    If live_plot=True, opens an interactive figure and updates it on each point.
    Uses the default 'viridis' colormap and auto color-scaling.
    """
    # build coords
    xlist = np.linspace(starts[0], stops[0], npts[0])
    ylist = np.linspace(starts[1], stops[1], npts[1])

    # pre-allocate results array: [target x, act x, target y, act y, serial, data, timestamp]
    Npts = npts[0] * npts[1]
    results = np.zeros((Npts, 7))

    # build scan order (with optional serpentine)
    scan_points = []
    for j, y in enumerate(ylist):
        row = [(i, j, x, y) for i, x in enumerate(xlist)]
        if serpentine and (j % 2 == 1):
            row.reverse()
        scan_points.extend(row)
    natural_order = np.empty(Npts, dtype=int)
    
    datafilehandle = open(filename, 'w')   
    datafilehandle.write(f"# Optical Power Meter Scan Data\n")
    datafilehandle.write("#Target X(um)\tActual X(um)\tTarget Y(um)\tActual Y(um)\tSerial\tPower(W)\tTime(s)\n")
        
    # set up live plot
    if live_plot:
        plt.ion()
        fig, ax = plt.subplots(figsize=(7, 6))
        Z = np.full((npts[1], npts[0]), np.nan)
        im = ax.imshow(
            Z,
            extent=[xlist[0], xlist[-1], ylist[0], ylist[-1]],
            origin='lower',
            aspect='auto',
            cmap='viridis',vmin=0, vmax=100, animated=True
        )
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('Power (W)')
        ax.set_xlabel('X (µm)')
        ax.set_ylabel('Y (µm)')
        ax.set_title('Real-Time Optical Power Map')
        
        # Force a clean initial draw, then cache the static background elements
        fig.canvas.draw()
        background = fig.canvas.copy_from_bbox(ax.bbox)
        plt.show(block=False)

    t0 = time.perf_counter()
    cury = None  # Initialize current y position
    texttime = 0

    for idx, (ix, iy, x, y) in enumerate(scan_points):
        pt_start = time.perf_counter()
        # Move X and Y stages
        pxerror,movingx = devices[0].move_abs(x)
        x_time = time.perf_counter() - pt_start
        count_func()
        if idx == 0:            
            lastpt_start = pt_start
            ptoptime = 0
            cury = y
            pyerror,movingy = devices[1].move_abs(y)
        else:
            ptoptime = lastpt_start - pt_start
            lastpt_start = pt_start
            if y != cury:
                pyerror,movingy = devices[1].move_abs(y)
                cury = y
        y_time = time.perf_counter() - x_time - pt_start
        time.sleep(wait_time)
        measx = devices[0].get_pos()  # Ensure the position is updated before measuring
        measy = devices[1].get_pos()  # Ensure the position is updated before measuringgit

        val = measure_func()
        #val = get_APD_countsMov()
        meas_time = time.perf_counter() - x_time - pt_start - y_time
        pt_time = time.perf_counter() - pt_start
        timestamp = time.time()
        results[idx] = (x, measx, y, measy, idx + 1, val, timestamp)
        natural_order[iy * npts[0] + ix] = idx

        datafilehandle.write(f"{x:.3f}\t{measx:.3f}\t{y:.3f}\t{measy:.3f}\t{idx + 1}\t{val:.6e}\t{timestamp}\n")
        # Update live plot and verbose print as before
        if live_plot:
            Z[iy, ix] = val
            im.set_data(Z)
            measured = Z[np.isfinite(Z)]
            im.set_clim(vmin=measured.min(), vmax=measured.max())

            # 3. Restore the cached background pixels (Instantly wipes old frame artifacts)
            fig.canvas.restore_region(background)

            # 4. Redraw ONLY the image object on top of the cached background
            ax.draw_artist(im)

            # 5. Push just the image bounding box region to the screen canvas
            fig.canvas.blit(ax.bbox)
            #fig.canvas.flush_events()
            plt.pause(0.005)
            #fig.canvas.draw()
            #fig.canvas.flush_events()
        plottime = time.perf_counter() - pt_time - pt_start
        if verbose:
            print(f"[{idx + 1}/{Npts}] x={x:.3f} measx={measx:.3f} y={y:.3f} measy={measy:.3f} errx={pxerror:.3f} erry={pyerror:.3f} | Time={pt_time:.2f}s ptop = {ptoptime:.2f}s xtime = {x_time:.2f}s ytime = {y_time:.2f}s meastime = {meas_time:.2f}s plotime = {plottime:.2f}s textime = {texttime:.2f}s → {val:.4e} W")
        texttime = time.perf_counter() - pt_time - pt_start - plottime
    total_time = time.perf_counter() - t0
    print(f"Scan complete: {Npts} pts in {total_time:.1f}s")

    # return to start
    if reset:
        devices[0].move_abs(starts[0])
        devices[1].move_abs(starts[1])

    # finalize the plot
    if live_plot:
        ax.set_title('Final Optical Power Map')
        im.set_data(Z)
        measured = Z[np.isfinite(Z)]
        im.set_clim(vmin=measured.min(), vmax=measured.max())
        im.set_animated(False)
        fig.canvas.draw();  fig.canvas.flush_events()
        plt.ioff()
    datafilehandle.close()
    results = results[natural_order]
    complete_filename = f"{os.path.splitext(filename)[0]}_complete{os.path.splitext(filename)[1]}"
    with open(complete_filename, 'w') as complete_file:
        complete_file.write("# Optical Power Meter Scan Data\n")
        complete_file.write("#Target X(um)\tActual X(um)\tTarget Y(um)\tActual Y(um)\tSerial\tPower(W)\tTime(s)\n")
        for row in results:
            complete_file.write(
                f"{row[0]:.3f}\t{row[1]:.3f}\t{row[2]:.3f}\t{row[3]:.3f}\t"
                f"{int(row[4])}\t{row[5]:.6e}\t{row[6]}\n"
            )
    os.remove(filename)
    return results, xlist, ylist


# ---- Main scan routine ----
def run_full_scan():
    # make sure no other software is holding the instruments before anything runs
    amc = ensure_amc_available(AMC_IP, AMC_PORT)   # connect to AMC100 (checked + freed)
    x_stage = AMC_Axis(amc, axis_id=1)
    y_stage = AMC_Axis(amc, axis_id=0)
    # z_stage = AMC_Axis(amc, axis_id=3)  # assuming axis 3 controls Z;;;;;;; reposition

    x_stage.enable()
    x_stage.closedloop(True)
    y_stage.enable()
    y_stage.closedloop(True)
    # z_stage.enable()

    # Set up TimeTagger
    print("Initializing TimeTagger...")
    tagger = ensure_timetagger_available()
    tagger.setTriggerLevel(channel=1, voltage=1.0)
    tagger.setTriggerLevel(channel=2, voltage=1.0)
    counter = TimeTagger.Counter(
        tagger=tagger,
        channels=[1, 2],
        binwidth=int(2e10),
        n_values=10
    )
    print("TimeTagger ready.")

    def get_APD_counts():
        duration_s = 0.4
        duration_ps = int(duration_s * 1e12)
        counter.startFor(capture_duration=duration_ps)
        counter.waitUntilFinished()
        data = counter.getData()
        return int(data[0].sum())
    
    def get_APD_countsMov():
        counter.waitUntilFinished()
        data = counter.getData()
        return int(data[0].sum())

    def APD_startcounts():        
        duration_s = 0.15
        duration_ps = int(duration_s * 1e12)
        counter.startFor(capture_duration=duration_ps)
    # scan parameters
    xdomain = [-2, 2]
    ydomain = [-2, 10]
    pts = [17, 49]

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M")
    foldertstamp = datetime.now().strftime("%Y_%m_%d")+'\\' 
    text_file_name = f"{timestamp}_optical_power_meter_scan.txt"
    folder = r"C:\\Code\\QuantumOpticsINRS\\Data\\"
    folder = os.path.join(folder, foldertstamp)
    os.makedirs(folder, exist_ok=True)
    file_name = os.path.join(folder, text_file_name)
    
    # run the sweep
    data_array, xlist, ylist = sweep_multi(
        devices=[x_stage, y_stage],
        starts=[xdomain[0], ydomain[0]],
        stops=[xdomain[1], ydomain[1]],
        npts=pts,
        measure_func=get_APD_countsMov,
        count_func = APD_startcounts,
        filename=file_name,
        wait_time=0.05,
        serpentine=False,
        verbose=False,
        live_plot=True
    )

    # disable axes
    # x_stage.disable()
    # y_stage.disable()

    complete_file_name = (
        f"{os.path.splitext(file_name)[0]}_complete{os.path.splitext(file_name)[1]}"
    )
    plot_name = os.path.join(folder, f"{timestamp}_optical_power_meter_scan.png")
    plt.savefig(plot_name, dpi=300)
    # save to text file (4 columns: X, Y, Serial, Power)
    

    print(f"Results saved to {complete_file_name}")


    plt.show()

    return complete_file_name, data_array


if __name__ == "__main__":
    run_full_scan()
