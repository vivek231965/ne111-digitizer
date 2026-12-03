"""
NE111 Plot Digitizer
====================
A single-page Streamlit app for extracting x-y data from an image of a graph.

Workflow
  1. Upload an image (png, jpg, gif, tiff - colour or greyscale).
  2. Calibrate: click the origin, a point on the x-axis and a point on the
     y-axis, and type the real values at those points.  Because calibration
     uses the two axis *directions*, rotated scans are handled automatically.
     Each axis can be linear or logarithmic (so semi-log and log-log work).
  3. Digitize: click on data points.  Several named datasets are supported,
     each drawn in its own colour.
  4. Export: download a CSV (row 1 = dataset names, row 2 = axis labels,
     then the x/y values side by side).

Bonus features: zoom/pan for precise clicking, and a live editable table -
editing a value moves the marker on the image.

Design note: every click is stored in ORIGINAL IMAGE PIXELS.  Data values are
computed from the calibration only when displayed or exported, so changing a
calibration value, an axis scale or the zoom never corrupts the points.
"""

import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
# Each dataset colour has a matching emoji so the colour can also be shown in
# drop-downs and table headers (which cannot be coloured directly).
PALETTE = [
    ("#1f77b4", "🔵"),
    ("#d62728", "🔴"),
    ("#2ca02c", "🟢"),
    ("#ff7f0e", "🟠"),
    ("#9467bd", "🟣"),
    ("#8c564b", "🟤"),
    ("#e6b800", "🟡"),
    ("#222222", "⚫"),
]
CALIB_COLOR = "#e6007e"  # magenta - not used by any dataset
CALIB_ORDER = ["O", "X", "Y"]
CALIB_TEXT = {
    "O": "the **origin** (where the axes meet, or any point whose x and y values you know)",
    "X": "a point **on the x-axis** whose x value you know (far from the origin is more accurate)",
    "Y": "a point **on the y-axis** whose y value you know (far from the origin is more accurate)",
}
MODES = ["① Calibrate axes", "② Digitize points"]
SAMPLE_PATH = Path(__file__).parent / "sample_plot.png"
UPLOAD_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff"]
RENDER_W = 1100  # pixel width the view is drawn at before the browser scales it


# --------------------------------------------------------------------------
# Pure helper functions (no Streamlit - these are unit-testable)
# --------------------------------------------------------------------------
def load_image(data: bytes):
    """Open any supported image and return (RGB PIL image, description).

    Handles greyscale, palette (GIF), transparency, CMYK and 16-bit / float
    TIFFs, which a plain .convert("RGB") would turn completely white.
    """
    im = Image.open(io.BytesIO(data))
    fmt = im.format or "image"
    try:
        im.seek(0)  # animated GIF / multi-page TIFF: use the first frame
    except EOFError:
        pass

    # High bit-depth greyscale -> stretch to 8-bit
    if im.mode in ("I", "I;16", "I;16B", "I;16L", "I;16N", "F"):
        arr = np.asarray(im, dtype=float)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        im = Image.fromarray(arr.astype(np.uint8), "L")

    # Transparent images -> flatten onto white
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg

    im = im.convert("RGB")
    try:
        im = ImageOps.exif_transpose(im)  # phone photos of plots
    except Exception:
        pass

    small = np.asarray(im.resize((min(im.width, 200), min(im.height, 200))), dtype=int)
    is_grey = np.abs(small - small.mean(axis=2, keepdims=True)).max() <= 3
    kind = "greyscale" if is_grey else "colour"
    return im, f"{fmt} · {im.width}×{im.height}px · {kind}"


def _to_fraction(v, v0, v1, log):
    """Where value v sits between v0 (=0) and v1 (=1) along an axis."""
    if log:
        return (math.log10(v) - math.log10(v0)) / (math.log10(v1) - math.log10(v0))
    return (v - v0) / (v1 - v0)


def _from_fraction(t, v0, v1, log):
    """Inverse of _to_fraction."""
    if log:
        return 10 ** (math.log10(v0) + t * (math.log10(v1) - math.log10(v0)))
    return v0 + t * (v1 - v0)


def calibration_problem(calib, vals, xlog, ylog):
    """Return a human-readable problem with the calibration, or None if OK."""
    if any(calib[k] is None for k in CALIB_ORDER):
        return "Calibration is not finished."
    x0, x1, y0, y1 = vals["x0"], vals["x1"], vals["y0"], vals["y1"]
    if x0 == x1:
        return "The origin x value and the x-axis point value must be different."
    if y0 == y1:
        return "The origin y value and the y-axis point value must be different."
    if xlog and (x0 <= 0 or x1 <= 0):
        return "A logarithmic x-axis needs positive calibration values (log of 0 or less is undefined)."
    if ylog and (y0 <= 0 or y1 <= 0):
        return "A logarithmic y-axis needs positive calibration values (log of 0 or less is undefined)."
    O, X, Y = (np.array(calib[k], float) for k in CALIB_ORDER)
    u, v = X - O, Y - O
    if np.linalg.norm(u) < 3 or np.linalg.norm(v) < 3:
        return "The axis points are too close to the origin - click points further away."
    cross = abs(u[0] * v[1] - u[1] * v[0]) / (np.linalg.norm(u) * np.linalg.norm(v))
    if cross < 0.17:  # axes less than ~10 degrees apart
        return "The x-axis and y-axis points are almost in a line - please re-click them."
    return None


def pixel_to_data(p, calib, vals, xlog, ylog):
    """Convert an image pixel (px, py) to data coordinates (x, y).

    Solve  P - O = a*(X - O) + b*(Y - O)  for (a, b).  a and b are the
    fractions travelled along each axis, measured in the scan's own axis
    directions - this is what makes rotated (or slightly skewed) scans work.
    """
    O, X, Y = (np.array(calib[k], float) for k in CALIB_ORDER)
    M = np.column_stack([X - O, Y - O])
    a, b = np.linalg.solve(M, np.array(p, float) - O)
    x = _from_fraction(a, vals["x0"], vals["x1"], xlog)
    y = _from_fraction(b, vals["y0"], vals["y1"], ylog)
    return float(x), float(y)


def data_to_pixel(x, y, calib, vals, xlog, ylog):
    """Inverse of pixel_to_data (used when the user edits the table)."""
    O, X, Y = (np.array(calib[k], float) for k in CALIB_ORDER)
    a = _to_fraction(x, vals["x0"], vals["x1"], xlog)
    b = _to_fraction(y, vals["y0"], vals["y1"], ylog)
    p = O + a * (X - O) + b * (Y - O)
    return float(p[0]), float(p[1])


def axis_tilt_degrees(calib):
    """Angle of the x-axis from horizontal (positive = counter-clockwise)."""
    O, X = np.array(calib["O"], float), np.array(calib["X"], float)
    d = X - O
    return math.degrees(math.atan2(-d[1], d[0]))


def fmt_num(v):
    """Compact number formatting for the CSV (6 significant figures)."""
    return f"{v:.6g}"


def build_csv(series, xlabel, ylabel):
    """series = [(dataset_name, [(x, y), ...]), ...]  ->  CSV text.

    Row 1: dataset names (each spanning an x and a y column)
    Row 2: axis labels
    Rows 3+: values, datasets side by side; shorter datasets are left blank.
    """
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([c for name, _ in series for c in (name, "")])
    w.writerow([c for _ in series for c in (xlabel, ylabel)])
    longest = max((len(pts) for _, pts in series), default=0)
    for i in range(longest):
        row = []
        for _, pts in series:
            row += [fmt_num(pts[i][0]), fmt_num(pts[i][1])] if i < len(pts) else ["", ""]
        w.writerow(row)
    return buf.getvalue()


def view_box(img_w, img_h, zoom, pan_x, pan_y):
    """Region of the original image shown at a zoom level.

    pan_x / pan_y are 0-100 (% position of the view centre).
    Returns (left, top, width, height) in original pixels.
    """
    cw, ch = img_w / zoom, img_h / zoom
    cx, cy = pan_x / 100 * img_w, pan_y / 100 * img_h
    left = min(max(cx - cw / 2, 0), img_w - cw)
    top = min(max(cy - ch / 2, 0), img_h - ch)
    return left, top, cw, ch


def frames_differ(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """True if the edited table has different numbers to the original."""
    if a.shape != b.shape:
        return True
    a2 = a.to_numpy(dtype=float)
    b2 = b.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return not np.allclose(a2, b2, rtol=1e-12, atol=0, equal_nan=True)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def render_view(img, box, disp_w, calib, datasets, active):
    """Crop/zoom the image and draw calibration marks and data points."""
    left, top, cw, ch = box
    disp_h = max(1, round(ch * disp_w / cw))
    view = img.resize((disp_w, disp_h), Image.LANCZOS,
                      box=(left, top, left + cw, top + ch))
    draw = ImageDraw.Draw(view)
    sx, sy = disp_w / cw, disp_h / ch

    def to_view(p):
        return (p[0] - left) * sx, (p[1] - top) * sy

    # Calibration axes and markers
    O = calib["O"]
    for k in ("X", "Y"):
        if O is not None and calib[k] is not None:
            draw.line([to_view(O), to_view(calib[k])], fill=CALIB_COLOR, width=3)
    font = _font(24)
    for k in CALIB_ORDER:
        if calib[k] is None:
            continue
        x, y = to_view(calib[k])
        r = 13
        draw.line([(x - r, y), (x + r, y)], fill=CALIB_COLOR, width=3)
        draw.line([(x, y - r), (x, y + r)], fill=CALIB_COLOR, width=3)
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], outline=CALIB_COLOR, width=3)
        draw.text((x + 10, y + 6), k, fill=CALIB_COLOR, font=font,
                  stroke_width=2, stroke_fill="white")

    # Data points - inactive datasets first so the active one is on top
    order = [n for n in datasets if n != active] + ([active] if active in datasets else [])
    for name in order:
        ds = datasets[name]
        r = 8 if name == active else 7
        for p in ds["points"]:
            x, y = to_view(p)
            if -r <= x <= disp_w + r and -r <= y <= disp_h + r:
                draw.ellipse([x - r, y - r, x + r, y + r], fill=ds["color"],
                             outline="white", width=2)
    return view


# --------------------------------------------------------------------------
# Session state and callbacks
# --------------------------------------------------------------------------
def ss():
    return st.session_state


def bump():
    """Mark the data as changed (forces the table editor to refresh)."""
    ss().version += 1


def flash(kind, msg):
    ss().flashes.append((kind, msg))


def unique_name(base="Dataset"):
    i = 1
    while f"{base} {i}" in ss().datasets:
        i += 1
    return f"{base} {i}"


def add_dataset(name):
    color, emoji = PALETTE[ss().color_i % len(PALETTE)]
    ss().color_i += 1
    ss().datasets[name] = {"color": color, "emoji": emoji, "points": []}
    ss().active_name = name
    bump()


def init_state():
    s = ss()
    s.setdefault("img_sig", None)
    s.setdefault("calib", {k: None for k in CALIB_ORDER})
    s.setdefault("datasets", {})
    s.setdefault("active_name", None)
    s.setdefault("color_i", 0)
    s.setdefault("last_click", None)
    s.setdefault("version", 0)
    s.setdefault("mode", MODES[0])
    s.setdefault("flashes", [])
    s.setdefault("use_sample", False)
    s.setdefault("zoom", 1.0)
    s.setdefault("pan_x", 50)
    s.setdefault("pan_y", 50)
    if not s.datasets:
        add_dataset("Dataset 1")
    # Streamlit drops a widget's state if the widget wasn't drawn on a run
    # (e.g. while the welcome screen is showing), so repair it here.
    if s.active_name not in s.datasets:
        s.active_name = list(s.datasets)[0]


def reset_for_new_image(sig):
    """New image: clear calibration and datasets, reset the view.

    last_click is deliberately NOT cleared - otherwise the previous image's
    final click would be replayed as the origin of the new image.
    """
    s = ss()
    s.img_sig = sig
    s.calib = {k: None for k in CALIB_ORDER}
    s.datasets = {}
    s.color_i = 0
    add_dataset("Dataset 1")
    s.mode = MODES[0]
    s.zoom, s.pan_x, s.pan_y = 1.0, 50, 50


def cb_add_dataset():
    name = ss().new_ds_name.strip() or unique_name()
    if name in ss().datasets:
        flash("warning", f"A dataset called “{name}” already exists.")
        return
    add_dataset(name)
    ss().new_ds_name = ""
    ss().mode = MODES[1]


def cb_rename(widget_key, old):
    new = ss()[widget_key].strip()
    if not new or new == old:
        return
    if new in ss().datasets:
        flash("warning", f"A dataset called “{new}” already exists.")
        return
    ss().datasets = {(new if k == old else k): v for k, v in ss().datasets.items()}
    ss().active_name = new
    bump()


def active_ds():
    """The active dataset - repaired first if its name is ever out of sync."""
    if ss().active_name not in ss().datasets:
        ss().active_name = list(ss().datasets)[0]
    return ss().datasets[ss().active_name]


def cb_select_dataset(widget_key, labels):
    chosen = ss()[widget_key]
    ss().active_name = labels.get(chosen, chosen)  # translate label -> real name
    bump()


def cb_undo_point():
    pts = active_ds()["points"]
    if pts:
        pts.pop()
        bump()
    else:
        flash("info", "This dataset has no points to undo.")


def cb_clear_points():
    active_ds()["points"] = []
    bump()


def cb_delete_dataset():
    active_ds()
    name = ss().active_name
    del ss().datasets[name]
    if not ss().datasets:
        add_dataset(unique_name())
    ss().active_name = list(ss().datasets)[-1]
    ss().confirm_delete = False
    flash("success", f"Deleted “{name}”.")
    bump()


def cb_undo_calib():
    for k in reversed(CALIB_ORDER):
        if ss().calib[k] is not None:
            ss().calib[k] = None
            break
    ss().mode = MODES[0]
    bump()


def cb_reset_calib():
    ss().calib = {k: None for k in CALIB_ORDER}
    ss().mode = MODES[0]
    bump()


def cb_use_sample():
    ss().use_sample = True

def cb_start_over():
    reset_for_new_image(ss().img_sig)


# --------------------------------------------------------------------------
# UI pieces
# --------------------------------------------------------------------------
CSS = """
<style>
  .block-container {padding-top: 2rem; padding-bottom: 2rem;}
  .stepper {display: flex; gap: .5rem; margin: .25rem 0 1rem 0; flex-wrap: wrap;}
  .step {flex: 1; min-width: 120px; padding: .5rem .75rem; border-radius: .6rem;
         border: 1px solid rgba(128,128,128,.35); font-size: .92rem; text-align: center;}
  .step.done {background: rgba(44,160,44,.12); border-color: rgba(44,160,44,.6);}
  .step.now  {background: rgba(31,119,180,.14); border-color: rgba(31,119,180,.9);
              font-weight: 600;}
  .legend-dot {display:inline-block; width:.8rem; height:.8rem; border-radius:50%;
               margin-right:.35rem; vertical-align:-1px; border:1px solid #fff;}
</style>
"""


def show_clickable_image(view):
    """Show the image scaled to fit its column and return the latest click.

    Uses the component's modern width="stretch" option, falling back to
    older option names if an older version of the component is installed.
    """
    attempts = ({"width": "stretch"}, {"use_column_width": "always"}, {"width": 600})
    for opts in attempts:
        try:
            return streamlit_image_coordinates(view, key="plot", **opts)
        except (TypeError, ValueError):
            continue
    return streamlit_image_coordinates(view, key="plot")


@st.cache_data(show_spinner=False)
def cached_load(data: bytes):
    return load_image(data)


def show_stepper(have_image, calibrated, n_points):
    steps = [
        ("1 · Upload", have_image),
        ("2 · Calibrate", calibrated),
        ("3 · Digitize", n_points > 0),
        ("4 · Export", False),
    ]
    current = next((i for i, (_, done) in enumerate(steps) if not done), 3)
    html = '<div class="stepper">'
    for i, (label, done) in enumerate(steps):
        cls = "done" if done else ("now" if i == current else "")
        icon = "✅" if done else ("👉" if i == current else "⬜")
        html += f'<div class="step {cls}">{icon} {label}</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)


def show_welcome():
    show_stepper(False, False, 0)
    st.markdown("### Extract numbers from a picture of a graph")
    c = st.columns(4)
    c[0].markdown("**1 · Upload**  \nPNG, JPG, GIF or TIFF, colour or greyscale, "
                  "using the uploader in the sidebar.")
    c[1].markdown("**2 · Calibrate**  \nClick the origin, a point on the x-axis and one on "
                  "the y-axis, then type their values. Rotated scans and log axes are fine.")
    c[2].markdown("**3 · Digitize**  \nClick data points. Add a named dataset for each "
                  "line; each gets its own colour.")
    c[3].markdown("**4 · Export**  \nCheck or edit the values in the table, then download "
                  "a CSV.")
    st.write("")
    if SAMPLE_PATH.exists():
        st.button("🧪 No image handy? Try a sample plot", on_click=cb_use_sample,
                  type="primary")


# --------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
    init_state()
    s = ss()
    if "_pending_mode" in s:  # mode change requested after the radio was drawn
        s.mode = s.pop("_pending_mode")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("📈 Plot Digitizer")
    st.caption("Made by Vivek Sharma")

    # ---------------- Sidebar: image ----------------
    with st.sidebar:
        st.header("1 · Image")
        up = st.file_uploader("Upload a plot image", type=UPLOAD_TYPES,
                              help="PNG, JPG, GIF or TIFF - colour or greyscale.")
    if up is not None:
        data, name = up.getvalue(), up.name
        s.use_sample = False
    elif s.use_sample and SAMPLE_PATH.exists():
        data, name = SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name
    else:
        show_welcome()
        return

    sig = hashlib.md5(data).hexdigest()
    if sig != s.img_sig:
        reset_for_new_image(sig)
    try:
        img, info = cached_load(data)
    except Exception as e:
        st.error(f"Sorry, that file couldn't be opened as an image ({e}).")
        return

    # ---------------- Sidebar: axes ----------------
    with st.sidebar:
        st.caption(f"**{name}** — {info}")
        st.button("🗑️ Start over (clear calibration and all points)",
          on_click=cb_start_over)
        st.header("2 · Axes")
        c1, c2 = st.columns(2)
        xlabel = c1.text_input("x-axis label", "x", key="xlabel").strip() or "x"
        ylabel = c2.text_input("y-axis label", "y", key="ylabel").strip() or "y"
        xlog = c1.radio("x scale", ["Linear", "Log"], key="xscale", horizontal=True) == "Log"
        ylog = c2.radio("y scale", ["Linear", "Log"], key="yscale", horizontal=True) == "Log"

        st.markdown("**Calibration values**")
        st.caption("Real values at the points you click on the image.")
        c1, c2 = st.columns(2)
        vals = {
            "x0": c1.number_input("Origin: x", value=0.0, format="%g", key="x0"),
            "y0": c2.number_input("Origin: y", value=0.0, format="%g", key="y0"),
            "x1": c1.number_input("X-axis point: x", value=1.0, format="%g", key="x1"),
            "y1": c2.number_input("Y-axis point: y", value=1.0, format="%g", key="y1"),
        }
        c1, c2 = st.columns(2)
        c1.button("↩️ Undo calib. point", on_click=cb_undo_calib,
                  disabled=all(v is None for v in s.calib.values()))
        c2.button("🔄 Reset calibration", on_click=cb_reset_calib,
                  disabled=all(v is None for v in s.calib.values()))

    problem = calibration_problem(s.calib, vals, xlog, ylog)
    calib_done = all(s.calib[k] is not None for k in CALIB_ORDER)
    calibrated = problem is None

    # ---------------- Sidebar: datasets ----------------
    with st.sidebar:
        st.header("3 · Datasets")
        names = list(s.datasets)
        # The dropdown shows labels like "🔵 Dataset 1 (3 pts)".  We keep our own
        # label -> name lookup so the real name is never confused with the label.
        labels = {f"{s.datasets[n]['emoji']}  {n}  ({len(s.datasets[n]['points'])} pts)": n
                  for n in names}
        label_list = list(labels)
        skey = f"active_select_{s.version}"
        st.selectbox(
            "Active dataset (new clicks go here)", label_list,
            index=names.index(s.active_name), key=skey,
            on_change=cb_select_dataset, args=(skey, labels),
        )
        active = s.active_name
        ds = s.datasets[active]
        rkey = f"rename_{active}_{s.version}"
        st.text_input("Rename active dataset", value=active, key=rkey,
                      on_change=cb_rename, args=(rkey, active),
                      help="Type a new name and press Enter.")
        c1, c2 = st.columns([3, 2])
        c1.text_input("New dataset name", key="new_ds_name",
                      placeholder=unique_name(), label_visibility="collapsed")
        c2.button("➕ Add", on_click=cb_add_dataset, help="Add a new dataset (line)")
        c1, c2 = st.columns(2)
        c1.button("↩️ Undo point", on_click=cb_undo_point, disabled=not ds["points"])
        c2.button("🧹 Clear points", on_click=cb_clear_points, disabled=not ds["points"])
        with st.expander("🗑️ Delete this dataset"):
            confirm = st.checkbox(f"Yes, delete “{active}” and its "
                                  f"{len(ds['points'])} points", key="confirm_delete")
            st.button("Delete dataset", on_click=cb_delete_dataset,
                      disabled=not confirm, type="primary")

    # ---------------- Main area ----------------
    n_points = sum(len(d["points"]) for d in s.datasets.values())
    show_stepper(True, calibrated, n_points)
    icons = {"success": "✅", "warning": "⚠️", "info": "ℹ️", "error": "❌"}
    for kind, msg in s.flashes:
        st.toast(msg, icon=icons.get(kind, "ℹ️"))
    s.flashes = []
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        st.radio("Mode", MODES, key="mode", horizontal=True, label_visibility="collapsed")
        digitizing = s.mode == MODES[1]

        # Instruction for what to click next
        next_k = next((k for k in CALIB_ORDER if s.calib[k] is None), None)
        if not digitizing:
            if next_k:
                step = CALIB_ORDER.index(next_k) + 1
                st.info(f"**Calibration {step}/3:** click {CALIB_TEXT[next_k]}. "
                        "Zoom in for precision.", icon="🎯")
            elif problem:
                st.error(problem, icon="⚠️")
            else:
                st.success(f"Calibration complete (x-axis tilt {axis_tilt_degrees(s.calib):+.2f}°). "
                           "Switch to **② Digitize points** to start clicking data.", icon="✅")
        else:
            if not calib_done:
                st.warning("Finish calibrating first: switch to **① Calibrate axes**.", icon="⚠️")
            elif problem:
                st.error(problem, icon="⚠️")
            else:
                st.info(f"Click on the points of **{ds['emoji']} {active}**. "
                        "Use the sidebar to add another dataset or undo a point.", icon="🖱️")

        # Zoom / pan controls (bonus feature)
        z1, z2, z3 = st.columns(3)
        zoom = z1.select_slider("🔍 Zoom", options=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
                                key="zoom", format_func=lambda z: f"{z:g}×")
        pan_x = z2.slider("↔ Pan left/right", 0, 100, key="pan_x", disabled=zoom == 1.0)
        pan_y = z3.slider("↕ Pan up/down", 0, 100, key="pan_y", disabled=zoom == 1.0)

        box = view_box(img.width, img.height, zoom, pan_x, pan_y)
        # Render at a fixed, sharp resolution; the component then scales it to
        # fit the column.  Clicks are converted back using the displayed size
        # that the component reports, so scaling never affects accuracy.
        view = render_view(img, box, RENDER_W, s.calib, s.datasets, active)
        click = show_clickable_image(view)

        # Legend
        legend = " &nbsp; ".join(
            f'<span class="legend-dot" style="background:{d["color"]}"></span>{n}'
            for n, d in s.datasets.items())
        legend += (f' &nbsp; <span class="legend-dot" style="background:{CALIB_COLOR}">'
                   '</span>calibration')
        st.markdown(f"<small>{legend}</small>", unsafe_allow_html=True)

    # ---------------- Handle a click ----------------
    if click is not None:
        click_id = (click.get("x"), click.get("y"), click.get("unix_time"))
        if click_id != s.last_click:  # the component repeats its last value on reruns
            s.last_click = click_id
            vw = click.get("width") or view.width
            vh = click.get("height") or view.height
            left, top, cw, ch = box
            px = left + click["x"] * cw / vw
            py = top + click["y"] * ch / vh
            if not digitizing:
                if next_k is None:
                    flash("info", "Calibration is already complete. Use Undo/Reset in the "
                                  "sidebar to change it, or switch to Digitize.")
                else:
                    s.calib[next_k] = (px, py)
                    if next_k == CALIB_ORDER[-1]:
                        s["_pending_mode"] = MODES[1]
                        flash("success", "Calibration complete! Now click your data points.")
            elif not calibrated:
                flash("warning", "That click wasn't recorded: finish calibrating first.")
            else:
                ds["points"].append((px, py))
            bump()
            st.rerun()

    # ---------------- Right column: table + export ----------------
    with right_col:
        if not calibrated:
            st.subheader("Data")
            st.caption("The data table appears once calibration is complete.")
            return

        st.subheader(f"{ds['emoji']} {active}")
        st.caption("Edit values to move the markers; select rows and press Delete to "
                   "remove them, or add rows at the bottom.")
        rows = [pixel_to_data(p, s.calib, vals, xlog, ylog) for p in ds["points"]]
        df = pd.DataFrame(rows, columns=["x", "y"], dtype=float)
        df.index = range(1, len(df) + 1)
        edited = st.data_editor(
            df, key=f"editor_{s.version}", num_rows="dynamic",
            column_config={
                "x": st.column_config.NumberColumn(xlabel, format="%.6g"),
                "y": st.column_config.NumberColumn(ylabel, format="%.6g"),
            },
        )
        if frames_differ(df.reset_index(drop=True), edited.reset_index(drop=True)):
            vals_arr = edited.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if np.isnan(vals_arr).any():
                st.caption("⏳ Enter both values in the new row to add the point.")
            else:
                new_pts, skipped = [], 0
                for x, y in vals_arr:
                    try:
                        new_pts.append(data_to_pixel(x, y, s.calib, vals, xlog, ylog))
                    except ValueError:  # e.g. log of a negative number
                        skipped += 1
                if skipped:
                    flash("warning", f"{skipped} value(s) skipped: log axes need positive numbers.")
                ds["points"] = new_pts
                bump()
                st.rerun()

        # Preview of everything that will be exported
        series = [(n, [pixel_to_data(p, s.calib, vals, xlog, ylog) for p in d["points"]])
                  for n, d in s.datasets.items()]
        st.markdown("**All datasets (CSV preview)**")
        cols = {}
        for (n, pts), d in zip(series, s.datasets.values()):
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            xk, yk = f"{d['emoji']} {n} · {xlabel}", f"{d['emoji']} {n} · {ylabel}"
            if xk == yk:
                xk, yk = xk + " (x)", yk + " (y)"
            cols[xk] = pd.Series(xs, dtype=float)
            cols[yk] = pd.Series(ys, dtype=float)
        preview = pd.DataFrame(cols)
        preview.index = range(1, len(preview) + 1)
        if preview.empty:
            st.caption("No points yet.")
        else:
            st.dataframe(preview, column_config={
                c: st.column_config.NumberColumn(format="%.6g") for c in preview.columns})

        csv_text = build_csv(series, xlabel, ylabel)
        stem = Path(name).stem
        st.download_button(
            "⬇️ Download CSV", data=csv_text.encode("utf-8-sig"),
            file_name=f"{stem}_digitized.csv", mime="text/csv",
            type="primary", disabled=n_points == 0,
        )
        st.caption("Row 1: dataset names · Row 2: axis labels · then x, y values.")


if __name__ == "__main__":
    main()
