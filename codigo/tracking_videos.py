"""Tracking de productos en video con el modelo final (ByteTrack y BoT-SORT).

Misma lógica que la sección 5 del notebook, como script de línea de comandos.
Se usó para generar los videos de resultados/ del video 11.05.32.

Uso:
    python tracking_videos.py ../resultados/modelo_final_best.pt ../videos/video_11.05.32.mp4 --conf 0.45

Genera tracking_<video>_<tracker>.mp4 e imprime, para cada tracker:
IDs por clase, cortes de cada track, cambios de clase y ticket por cruce de línea.
"""
import argparse, collections
from pathlib import Path
import cv2, yaml
from ultralytics import YOLO
from ultralytics.utils import ROOT as UL_ROOT

ap = argparse.ArgumentParser()
ap.add_argument("weights"); ap.add_argument("video")
ap.add_argument("--conf", type=float, default=0.45, help="umbral elegido en validación")
ap.add_argument("--line", type=float, default=0.5, help="posición relativa de la línea de cobro (horizontal)")
ap.add_argument("--track_buffer", type=int, default=60)
args = ap.parse_args()

def tracker_cfg(name):
    cfg = yaml.safe_load(open(UL_ROOT / "cfg" / "trackers" / f"{name}.yaml"))
    cfg["track_buffer"] = args.track_buffer
    out = f"{name}_custom.yaml"; yaml.safe_dump(cfg, open(out, "w")); return out

for trk in ["bytetrack", "botsort"]:
    model = YOLO(args.weights); N = model.names
    cap = cv2.VideoCapture(args.video); fps = cap.get(5); W, H = int(cap.get(3)), int(cap.get(4)); cap.release()
    out_path = f"tracking_{Path(args.video).stem}_{trk}.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    T = collections.defaultdict(lambda: {"cls": collections.Counter(), "fr": [], "y": []})
    line = args.line * H; charged = {}
    for f, r in enumerate(model.track(args.video, stream=True, persist=True, conf=args.conf, imgsz=640,
                                      tracker=tracker_cfg(trk), verbose=False)):
        if r.boxes.id is not None:
            for tid, c, (x, y, w, h) in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(), r.boxes.xywh.cpu().numpy()):
                t = T[tid]; t["cls"][c] += 1; t["fr"].append(f); t["y"].append(y)
                # se cobra una sola vez, la primera vez que el centro cruza la línea
                if tid not in charged and len(t["y"]) > 1 and (t["y"][-2] - line) * (y - line) <= 0:
                    charged[tid] = f
        im = r.plot(); cv2.line(im, (0, int(line)), (W, int(line)), (0, 0, 255), 2)
        ticket = collections.Counter(N[T[t]["cls"].most_common(1)[0][0]] for t in charged)
        txt = ", ".join(f"{k} x{v}" for k, v in ticket.items()).replace("í", "i")
        for k, chunk in enumerate([txt[i:i + 38] for i in range(0, len(txt), 38)] or [""]):
            cv2.putText(im, ("Ticket: " if k == 0 else "        ") + chunk, (8, 24 + 22 * k),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        writer.write(im)
    writer.release()
    print(f"\n== {trk} -> {out_path}")
    byc = collections.defaultdict(list)
    for tid, t in sorted(T.items()):
        c = t["cls"].most_common(1)[0][0]; byc[N[c]].append(tid)
        gaps = sum(1 for a, b in zip(t["fr"], t["fr"][1:]) if b - a > 1)
        flips = {N[k]: v for k, v in t["cls"].items()} if len(t["cls"]) > 1 else ""
        print(f"  id {tid:3d} {N[c]:8s} frames {t['fr'][0]:3d}-{t['fr'][-1]:3d} ({len(t['fr'])} det, {gaps} cortes) "
              f"cobrado={'sí@' + str(charged[tid]) if tid in charged else 'no'} {('cambio de clase ' + str(flips)) if flips else ''}")
    print("  IDs por clase:", {k: len(v) for k, v in byc.items()})
    print("  ticket por cruce de línea:", dict(collections.Counter(N[T[t]['cls'].most_common(1)[0][0]] for t in charged)))
