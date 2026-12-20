#play_mj.py  Watch a trained Acinonyx policy in plain MuJoCo (acx.py), CPU only, out comes an mp4
# Same idea as Mac's play_mj: load the rsl_rl checkpoint, rebuild Isaac's 55 obs, drive acx.drive at 1 kHz, policy at 50 Hz. frames go straight into ffmpeg. doubles as a sim2sim check.
# render while training is fine, it stays off the GPU. usage (from ACINONYX/train): uv run --project ../../IsaacLab --extra importers python play_mj.py <model.pt> [out.mp4] [speeds m/s comma list]
import glob
import os
import subprocess
import sys
import numpy as np
import torch
import mujoco
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import acx  # noqa: E402
import trot_ref  # noqa: E402

SEG = float(os.environ.get("ACX_SEG", 4.0))   # s per speed segment, get-up wants 6
DECIM = 20                         # 1 ms physics, 50 Hz policy, same as Isaac
FPS, W, H = 30, 1920, 1080   # 1080p, mjcf offscreen buffer gets bumped to match in look()
JOINTS = [f"{n}_{j}" for n, _, _ in acx.LEGS for j in ("ab", "hip", "knee", "spring")]   # Isaac's 16, from the train log
ACTED = [j for j in JOINTS if not j.endswith("spring")]
SCALE = np.array([0.15 if j.endswith("ab") else 0.5 for j in ACTED])   # acx_task action scale
FFMPEG = glob.glob(os.path.join(HERE, "..", ".venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg-*.exe"))


def policy(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    if sd["mlp.0.weight"].shape[1] != 55:
        raise SystemExit(f"{path}: {sd['mlp.0.weight'].shape[1]} inputs, Isaac task gives 55")
    net = torch.nn.Sequential(torch.nn.Linear(55, 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(),
                              torch.nn.Linear(128, 128), torch.nn.ELU(), torch.nn.Linear(128, 12))
    net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})
    net.eval()
    return lambda o: net(torch.as_tensor(o, dtype=torch.float32)).detach().numpy()


VIS = os.path.join(HERE, "out", "vis")
METAL, RED, DARK = ".55 .57 .6 1", ".8 .3 .3 1", ".12 .12 .14 1"   # red shank like the red spring on the old capsule model


def parts_xml(xml):
    """bolt the heph_v4 meshes from vis_parts.py onto the bodies, see-only (group 1, no contact, no mass)"""
    if not os.path.exists(os.path.join(VIS, "frame.stl")):
        raise SystemExit(f"no meshes in {VIS}, run vis_parts.py first")
    vis = 'group="1" contype="0" conaffinity="0" density="0"'
    names = ["frame"] + [f"abad_{n}" for n, _, _ in acx.LEGS] + [f"{k}_{s}" for k in ("thigh", "shank") for s in "LR"]
    assets = "".join(f'\n    <mesh name="{k}" file="{os.path.join(VIS, k + ".stl")}"/>' for k in names)
    xml = xml.replace("<asset>", "<asset>" + assets, 1)
    body = f'\n      <geom type="mesh" mesh="frame" rgba="{METAL}" {vis}/>'
    for n, sx, sy in acx.LEGS:   # ab/ad actuators sit in the frame, output face at the end face
        body += f'\n      <geom type="cylinder" pos="{sx * 0.3615} {sy * acx.BODY["hip_y_m"]} 0" euler="0 1.5708 0" size="0.046 0.0375" rgba="{DARK}" {vis}/>'
    xml = xml.replace('<freejoint name="root"/>', '<freejoint name="root"/>' + body, 1)
    for n, sx, sy in acx.LEGS:
        side = "L" if sy > 0 else "R"
        mod = f'<geom type="mesh" mesh="abad_{n}" rgba="{METAL}" {vis}/>'
        for y in (0.0795, 0.1545):   # knee + hip actuator stacked on the hip axis
            mod += f'<geom type="cylinder" pos="0 {sy * y} 0" euler="1.5708 0 0" size="0.046 0.0375" rgba="{DARK}" {vis}/>'
        xml = xml.replace(f'<joint name="{n}_ab"', mod + f'\n       <joint name="{n}_ab"', 1)
        xml = xml.replace(f'<joint name="{n}_hip"', f'<geom type="mesh" mesh="thigh_{side}" rgba="{METAL}" {vis}/>\n        <joint name="{n}_hip"', 1)
        xml = xml.replace(f'<joint name="{n}_knee"', f'<geom type="mesh" mesh="shank_{side}" rgba="{RED}" {vis}/>\n          <joint name="{n}_knee"', 1)
    return xml


def look():
    """acx.load() but with a checker floor, more light and the real parts on, so you can see it move. video only, the sim model stays as is"""
    xml = acx.mjcf().replace('offwidth="960" offheight="540"', f'offwidth="{W}" offheight="{H}"', 1)
    xml = xml.replace("<worldbody>", """<asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".25 .26 .28" rgb2=".12 .13 .15" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="1000 1000" reflectance=".1"/>
  </asset>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse=".7 .7 .7"/>""", 1)
    xml = xml.replace('<geom name="floor" type="plane" size="200 5 0.1"', '<geom name="floor" type="plane" size="1000 1000 0.1" material="grid"', 1)
    xml = parts_xml(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    # hide the sim's stand-in box + capsules where a real part covers them. spring, toe and foot stay
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if m.geom_group[g] == 0 and (b == "body" or b.endswith(("_module", "_thigh", "_shank"))):
            m.geom_rgba[g, 3] = 0.0
    d = mujoco.MjData(m)
    hip, knee = acx.stand_angles()
    for n, _, _ in acx.LEGS:
        d.qpos[m.joint(f"{n}_hip").qposadr] = hip
        d.qpos[m.joint(f"{n}_knee").qposadr] = knee
    mujoco.mj_forward(m, d)
    return m, d

def main():
    if not FFMPEG:
        raise SystemExit("no ffmpeg, pip install imageio-ffmpeg into ACINONYX/.venv")
    ck = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out", "acx_run.mp4")
    speeds = [float(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "2,4,6").split(",")]
    act = policy(ck)
    period = trot_ref.ref_fn(np.load(trot_ref.SRC, allow_pickle=True).item())[0]   # gait clock period, same as the task

    m, d = look()
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    aid = np.array([m.actuator(j).id for j in ACTED])
    hip, knee = acx.stand_angles()
    q0 = np.array([0.0 if j.endswith(("ab", "spring")) else hip if j.endswith("hip") else knee for j in JOINTS])
    q0a = q0[[JOINTS.index(j) for j in ACTED]]
    body = m.body("body").id

    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, body, 3.0, 120, -12
    enc = subprocess.Popen([FFMPEG[0], "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out],
                           stdin=subprocess.PIPE)

    last, q_des, v_bus = np.zeros(12), q0a.copy(), acx.BUS["v_oc"]
    log, fell = {v: [] for v in speeds}, None
    grip = {v: [] for v in speeds}   # (normal N, sideways+fore-aft N) per foot contact, for the slip question
    feet = {m.geom(f"{n}_foot").id for n, _, _ in acx.LEGS}
    MU = m.geom_friction[min(feet), 0]   # sim floor/foot friction, the ratio can't go past it
    f6 = np.zeros(6)
    steps = int(SEG * len(speeds) / m.opt.timestep)
    every = int(round(1 / (FPS * m.opt.timestep)))
    try:
        font = ImageFont.truetype("consola.ttf", 38)
    except OSError:
        font = ImageFont.load_default()
    v_show = 0.0
    lim = {v: [] for v in speeds}   # per actuator step: torque-capped?, |w|/w_noload, bus V. tells if the motors or the policy set top speed
    jq, jd = m.jnt_qposadr[m.actuator_trnid[:, 0]], m.jnt_dofadr[m.actuator_trnid[:, 0]]
    kind = np.array([m.actuator(i).name.split("_")[-1] for i in range(m.nu)])
    mode = os.environ.get("ACX_PLAY", "run")   # run | kick (side kick every 2 s) | getup (dropped in a random pose each segment)
    rng = np.random.default_rng(3)
    g_prev = -1.0
    hip_h = acx.EXT * (acx.UPPER + acx.LOWER) + acx.CON["foot_r_m"]   # same stand height the Isaac reset uses
    root_q = m.jnt_qposadr[m.joint("root").id]
    note, note_until = "", -1.0
    # demo: run, get kicked over at ACX_KICKS seconds, the get-up policy takes over once it's past ~70 deg, hands back once it stands still
    getup_act = policy(os.environ["ACX_GETUP"]) if mode == "demo" else None
    kicks = [float(k) for k in os.environ.get("ACX_KICKS", "5,15").split(",")] if mode == "demo" else []
    state, t_run0, still = "run", 0.0, 0.0
    for i in range(steps):
        t = i * m.opt.timestep
        v_cmd = v_key = speeds[min(int(t // SEG), len(speeds) - 1)]   # v_key: the segment, for the logs, demo bends v_cmd
        if mode == "demo":
            if kicks and t >= kicks[0]:
                kicks.pop(0)
                side = rng.choice([-1.0, 1.0])
                d.qvel[1] += side * 3.0       # 2x the hardest training kick, sideways
                d.qvel[3] += side * 16.0      # + a roll, so it goes all the way over (12 let it catch itself)
                note, note_until = "BIG KICK", t + 0.8
                print(f"  {t:5.2f} s: big kick")
            if state == "run" and g_prev > -0.3:
                state, last[:] = "getup", 0.0
                note, note_until = "DOWN, GET-UP POLICY", t + 1.5
                print(f"  {t:5.2f} s: down, get-up takes over")
            elif state == "getup":
                still = still + m.opt.timestep if (g_prev < -0.95 and np.linalg.norm(d.qvel[3:6]) < 1.0) else 0.0
                if still > 0.5:
                    state, t_run0, last[:] = "run", t, 0.0
                    note, note_until = "BACK UP, RUNNING", t + 1.5
                    print(f"  {t:5.2f} s: standing, run policy back")
            v_cmd = 0.0 if state == "getup" else min(v_cmd, 0.5 + (t - t_run0))   # ramp up after getting up, like ACS trained it
        if mode == "kick" and i > 0 and i % int(2.0 / m.opt.timestep) == 0 and t % SEG > 1.0:
            side = rng.choice([-1.0, 1.0])
            d.qvel[1] += side * 1.5          # same size as the hardest training kick
            d.qvel[5] += rng.uniform(-1.0, 1.0)
            note, note_until = f"KICK {'left' if side > 0 else 'right'} 1.5 m/s", t + 0.6
        if mode == "getup" and i % int(SEG / m.opt.timestep) == 0:
            u = rng.random(3)                 # uniform random rotation, same as the training reset
            d.qpos[root_q:root_q + 3] = [d.qpos[root_q], d.qpos[root_q + 1], hip_h + rng.uniform(0.3, 0.6)]
            d.qpos[root_q + 3:root_q + 7] = [np.sqrt(u[0]) * np.cos(2 * np.pi * u[2]), np.sqrt(1 - u[0]) * np.sin(2 * np.pi * u[1]),
                                             np.sqrt(1 - u[0]) * np.cos(2 * np.pi * u[1]), np.sqrt(u[0]) * np.sin(2 * np.pi * u[2])]
            d.qpos[qa] = q0 + np.where(np.isin(JOINTS, ACTED), rng.uniform(-1.0, 1.0, len(JOINTS)), 0.0)
            d.qvel[:] = 0.0
            last[:] = 0.0
            note, note_until = "DROPPED", t + 0.8
        R = d.xmat[body].reshape(3, 3)
        g = R.T @ [0, 0, -1.0]
        g_prev = g[2]
        if i % DECIM == 0:
            p = 2 * np.pi * ((t / period) % 1.0)
            obs = np.concatenate([d.qvel[3:6], g, [v_cmd, 0, 0], d.qpos[qa] - q0, d.qvel[da], last, [np.sin(p), np.cos(p)]])
            last = np.clip((getup_act if state == "getup" else act)(np.clip(obs, -100, 100)), -100, 100)
            q_des = q0a + SCALE * last
        tgt = np.zeros(m.nu)
        tgt[aid] = q_des
        v_bus = acx.drive(m, d, tgt, v_bus)
        if t % SEG > 1.5:
            want = acx.KP * (tgt - d.qpos[jq]) - acx.KD * d.qvel[jd]
            w0 = acx._cache[id(m)][2]["w_noload"]
            lim[v_key].append(((np.abs(want) > 5) & (np.abs(d.ctrl) < 0.95 * np.abs(want)), np.abs(d.qvel[jd]) / w0, v_bus))
        mujoco.mj_step(m, d)
        if t % SEG > 1.5:          # skip the speed-up part of each segment
            log[v_key].append((d.qvel[0], np.hypot(d.qvel[0], d.qvel[1])))   # straight ahead, and any direction (no heading hold)
            for c in range(d.ncon):
                if d.contact[c].geom1 in feet or d.contact[c].geom2 in feet:
                    mujoco.mj_contactForce(m, d, c, f6)   # contact frame: normal, then the 2 friction directions
                    grip[v_key].append((f6[0], np.hypot(f6[1], f6[2])))
        if fell is None and g[2] > -0.7 and mode not in ("getup", "demo"):
            fell = t
        if i % every == 0:
            ren.update_scene(d, cam)
            v_show += 0.15 * (np.hypot(d.qvel[0], d.qvel[1]) - v_show)   # smoothed ground speed, raw flickers per stride
            img = Image.fromarray(ren.render())
            ImageDraw.Draw(img).text((32, 26), f"{v_show:5.2f} m/s\n{v_show * 3.6:5.1f} km/h\n{v_show * 2.23694:5.1f} mph",
                                     font=font, fill=(235, 235, 235), stroke_width=3, stroke_fill=(0, 0, 0))
            if t < note_until:
                ImageDraw.Draw(img).text((32, 190), note, font=font, fill=(240, 90, 80), stroke_width=3, stroke_fill=(0, 0, 0))
            enc.stdin.write(img.tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise SystemExit("ffmpeg died, no video")
    print(f"{os.path.basename(ck)} in plain MuJoCo, {len(speeds) * SEG:.0f} s -> {out}")
    for v, xs in log.items():
        if xs:
            print(f"  cmd {v:4.1f} m/s -> actual {np.mean([x for x, _ in xs]):5.2f} m/s along x, {np.mean([h for _, h in xs]):5.2f} m/s ground speed")
    print(f"  {'fell over at %.1f s' % fell if fell is not None else 'stayed up the whole way'}")
    print("  motor limits per joint type: % of time torque-capped, p99 joint speed as % of no-load speed, lowest bus V")
    for v, xs in lim.items():
        if xs:
            cap = np.array([x[0] for x in xs]); ws = np.array([x[1] for x in xs])
            row = ", ".join(f"{k} {100 * cap[:, kind == k].mean():3.0f}% / {100 * np.percentile(ws[:, kind == k], 99):3.0f}%" for k in ("ab", "hip", "knee"))
            print(f"  cmd {v:4.1f}: {row}, bus {min(x[2] for x in xs):5.1f} V")
    bw = sum(m.body_mass) * 9.81
    print(f"  foot forces per foot (body weight {bw:.0f} N). mu used = friction / normal, sim friction {MU:.2f}")
    for v, fs in grip.items():
        f = np.array(fs) if fs else np.zeros((0, 2))
        f = f[f[:, 0] > 50.0] if len(f) else f   # ignore feet just touching down
        if len(f):
            print(f"  cmd {v:4.1f}: peak normal {f[:, 0].max():6.0f} N ({f[:, 0].max() / bw:4.1f}x bw), peak friction {f[:, 1].max():5.0f} N, "
                  f"mu used median {np.median(f[:, 1] / f[:, 0]):4.2f}, p90 {np.percentile(f[:, 1] / f[:, 0], 90):4.2f}, "
                  f"at the limit (sliding) {100 * np.mean(f[:, 1] / f[:, 0] > 0.97 * MU):3.0f}% of stance")


if __name__ == "__main__":
    main()
